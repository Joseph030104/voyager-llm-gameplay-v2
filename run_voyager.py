"""Entry point for one Voyager run against a local OpenAI-compatible model server.

Every option can also come from an environment variable (shown in brackets),
which is how docker-compose passes them in. A run directory holds the
checkpoint, the per-call LLM log and run metadata; re-running with the same
--run-dir resumes from the checkpoint automatically.

Example:
    python run_voyager.py --model qwen3:8b --run-dir runs/qwen3-8b/seed1 --max-iterations 160
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path


def env(name: str, default=None):
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=env("VOYAGER_MODEL"), help="model for every agent [VOYAGER_MODEL]")
    p.add_argument("--action-model", default=env("VOYAGER_ACTION_MODEL"), help="override for the action agent")
    p.add_argument("--curriculum-model", default=env("VOYAGER_CURRICULUM_MODEL"))
    p.add_argument("--critic-model", default=env("VOYAGER_CRITIC_MODEL"))
    p.add_argument("--skill-model", default=env("VOYAGER_SKILL_MODEL"))
    p.add_argument("--qa-model", default=env("VOYAGER_QA_MODEL"))
    p.add_argument("--temperature", type=float, default=float(env("VOYAGER_TEMPERATURE", 0)))
    p.add_argument("--run-dir", default=env("VOYAGER_RUN_DIR", "runs/default"), help="[VOYAGER_RUN_DIR]")
    p.add_argument("--skill-library-dir", default=env("VOYAGER_SKILL_LIBRARY_DIR"),
                   help="reuse a learned skill library (zero-shot / transfer runs)")
    p.add_argument("--max-iterations", type=int, default=int(env("VOYAGER_MAX_ITERATIONS", 160)),
                   help="[VOYAGER_MAX_ITERATIONS] upstream paper used 160; the 2025 capstone used 400")
    p.add_argument("--mc-host", default=env("MC_HOST", "localhost"))
    p.add_argument("--mc-port", type=int, default=int(env("MC_PORT", 25565)))
    p.add_argument("--mineflayer-port", type=int, default=int(env("MINEFLAYER_PORT", 3000)))
    p.add_argument("--llm-timeout", type=int, default=int(env("VOYAGER_LLM_TIMEOUT", 1200)),
                   help="seconds per LLM request; the capstone needed 1200 for CPU inference")
    p.add_argument("--env-timeout", type=int, default=int(env("VOYAGER_ENV_TIMEOUT", 600)))
    p.add_argument("--lessons", action="store_true", default=env("VOYAGER_LESSONS", "0") == "1",
                   help="[VOYAGER_LESSONS=1] lesson memory: learn lessons from errors across tasks (off by default)")
    p.add_argument("--lesson-model", default=env("VOYAGER_LESSON_MODEL"), help="model that writes lessons")
    p.add_argument("--goal", action="store_true", default=env("VOYAGER_GOAL", "0") == "1",
                   help="[VOYAGER_GOAL=1] goal mode: the curriculum works through the advancements in voyager/goals.py")
    p.add_argument("--goal-skip-iters", type=int, default=int(env("VOYAGER_GOAL_SKIP_ITERS", 0)),
                   help="[VOYAGER_GOAL_SKIP_ITERS] goal mode: set a goal aside after this many iterations "
                        "without unlocking it (0 = strict order, the default)")
    p.add_argument("--critic-delta", action="store_true", default=env("VOYAGER_CRITIC_DELTA", "0") == "1",
                   help="[VOYAGER_CRITIC_DELTA=1] show the critic the height and item changes since the task "
                        "started (off by default)")
    p.add_argument("--critic-check", action="store_true", default=env("VOYAGER_CRITIC_CHECK", "0") == "1",
                   help="[VOYAGER_CRITIC_CHECK=1] overrule the critic's success when the game shows the task "
                        "added nothing (voyager/agents/task_check.py); with --critic-delta also critic rules "
                        "to judge by the changes")
    p.add_argument("--action-rules", action="store_true",
                   default=env("VOYAGER_ACTION_RULES", "0") == "1",
                   help="[VOYAGER_ACTION_RULES=1] action agent rules 12-14: only what the task does counts, "
                        "check then act, report only what happened")
    p.add_argument("--qa-goal", action="store_true", default=env("VOYAGER_QA_GOAL", "0") == "1",
                   help="[VOYAGER_QA_GOAL=1] goal mode: the curriculum's question step sees the goal and asks "
                        "what it needs")
    p.add_argument("--qa-no-think", action="store_true", default=env("VOYAGER_QA_NO_THINK", "0") == "1",
                   help="[VOYAGER_QA_NO_THINK=1] send reasoning_effort=none for the curriculum questions "
                        "and answers")
    p.add_argument("--curriculum-rules", action="store_true", default=env("VOYAGER_CURRICULUM_RULES", "0") == "1",
                   help="[VOYAGER_CURRICULUM_RULES=1] goal mode: planning rules 9-11, and failed tasks "
                        "shown as 'try another way', not 'too hard'")
    p.add_argument("--mc-world-dir", default=env("VOYAGER_MC_WORLD_DIR"),
                   help="[VOYAGER_MC_WORLD_DIR] server world directory, read only; enables advancement scoring")
    p.add_argument("--fresh", action="store_true", help="ignore an existing checkpoint in --run-dir")
    args = p.parse_args(argv)
    if not args.model:
        p.error("--model (or VOYAGER_MODEL) is required")
    return args


def main(argv=None):
    args = parse_args(argv)
    run_dir = Path(args.run_dir).resolve()
    ckpt_dir = run_dir / "ckpt"
    resume = (ckpt_dir / "curriculum" / "completed_tasks.json").exists() and not args.fresh
    run_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("VOYAGER_LLM_LOG", str(run_dir / "llm_calls.jsonl"))

    models = {
        "action": args.action_model or args.model,
        "curriculum": args.curriculum_model or args.model,
        "critic": args.critic_model or args.model,
        "skill": args.skill_model or args.model,
        "qa": args.qa_model or args.model,
    }
    if args.lessons:
        models["lesson"] = args.lesson_model or models["action"]
    meta = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "resume": resume,
        "models": models,
        "embed_model": env("VOYAGER_EMBED_MODEL", "nomic-embed-text"),
        "llm_base_url": env("VOYAGER_LLM_BASE_URL", "http://localhost:11434/v1"),
        "temperature": args.temperature,
        "llm_extra_body": json.loads(env("VOYAGER_LLM_EXTRA_BODY", "null")),
        "max_iterations": args.max_iterations,
        "lessons": args.lessons,
        "goal": args.goal,
        "goal_skip_iters": args.goal_skip_iters,
        "critic_delta": args.critic_delta,
        "critic_check": args.critic_check,
        "action_rules": args.action_rules,
        "qa_goal": args.qa_goal,
        "qa_no_think": args.qa_no_think,
        "curriculum_rules": args.curriculum_rules,
        "mc_world_dir": args.mc_world_dir,
        "mc": f"{args.mc_host}:{args.mc_port}",
        # what the run cannot record by itself: passed in by docker-compose from the host
        "mc_seed": env("VOYAGER_MC_SEED"),
        "git_commit": env("VOYAGER_GIT_COMMIT"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    with open(run_dir / "run_meta.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(meta, ensure_ascii=False) + "\n")
    print(json.dumps(meta, indent=2, ensure_ascii=False))

    from voyager import Voyager  # imported late so --help works without deps

    voyager = Voyager(
        mc_host=args.mc_host,
        mc_port=args.mc_port,
        server_port=args.mineflayer_port,
        max_iterations=args.max_iterations,
        env_request_timeout=args.env_timeout,
        openai_api_request_timeout=args.llm_timeout,
        action_agent_model_name=models["action"],
        action_agent_temperature=args.temperature,
        curriculum_agent_model_name=models["curriculum"],
        curriculum_agent_temperature=args.temperature,
        curriculum_agent_qa_model_name=models["qa"],
        curriculum_agent_qa_temperature=args.temperature,
        critic_agent_model_name=models["critic"],
        critic_agent_temperature=args.temperature,
        skill_manager_model_name=models["skill"],
        skill_manager_temperature=args.temperature,
        ckpt_dir=str(ckpt_dir),
        skill_library_dir=args.skill_library_dir,
        resume=resume,
        lesson_memory=args.lessons,
        lesson_model_name=models.get("lesson"),
        goal_mode=args.goal,
        goal_skip_iters=args.goal_skip_iters,
        mc_world_dir=args.mc_world_dir,
        critic_delta=args.critic_delta,
        critic_check=args.critic_check,
        action_rules=args.action_rules,
        qa_goal=args.qa_goal,
        qa_no_think=args.qa_no_think,
        curriculum_rules=args.curriculum_rules,
    )
    try:
        result = voyager.learn()
        from voyager.goals import TECH_TREE

        advancements = voyager.read_advancements(save=True)  # the game's own record
        with open(run_dir / "result.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "completed_tasks": result["completed_tasks"],
                    "failed_tasks": result["failed_tasks"],
                    "skills": sorted(result["skills"].keys()),
                    "item_vs_iter": voyager.recorder.item_vs_iter,
                    "iterations": voyager.recorder.iteration,
                    "advancements": advancements,
                    "advancement_iterations": voyager.advancement_iters,
                    "tech_tree_unlocked": [a for a in TECH_TREE if a in advancements],
                    "goal_skips": voyager.goal_tracker.skips,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )
    finally:
        voyager.close()


if __name__ == "__main__":
    main()
