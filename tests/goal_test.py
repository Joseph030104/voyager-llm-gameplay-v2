"""Offline test of advancement scoring and goal mode (VOYAGER_GOAL=1), reusing the smoke test's fakes.

The fake environment plays the server: when the bot runs /save-all it writes
the advancement file, and "Minecraft" (story/root) is unlocked once the bot
has mined a log. Checks: the offline UUID, parsing of the server's file, the
goal shown to the curriculum moves on after an unlock, iterations are
recorded, result.json carries the score, and nothing changes without --goal.
Run with:  python tests/goal_test.py
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import smoke_test as S  # noqa: E402
from voyager import goals  # noqa: E402

CURRICULUM_MESSAGES: list[tuple[str, str]] = []
CRITIC_MESSAGES: list[str] = []
ACTION_SYSTEMS: list[str] = []
CRITIC_SYSTEMS: list[str] = []
_orig_chat_reply = S.chat_reply


def chat_reply(messages):
    if "tells me the next immediate task" in messages[0]["content"]:
        CURRICULUM_MESSAGES.append((messages[0]["content"], messages[1]["content"]))
    if "assesses my progress" in messages[0]["content"]:
        CRITIC_MESSAGES.append(messages[1]["content"])
        CRITIC_SYSTEMS.append(messages[0]["content"])
    if "writes Mineflayer javascript code" in messages[0]["content"]:
        ACTION_SYSTEMS.append(messages[0]["content"])
    return _orig_chat_reply(messages)


S.chat_reply = chat_reply
WORLD = Path(tempfile.mkdtemp(prefix="voyager-world-"))
SAVES = []


class ServerEnv(S.FakeEnv):
    def step(self, code, programs=""):
        if "/save-all" in code:
            SAVES.append(code)
            adv = {"minecraft:recipes/misc/stick": {"criteria": {"has_planks": "2026-12-10 01:00:00 +0000"}, "done": True}}
            if self.inventory.get("oak_log"):
                adv["minecraft:story/root"] = {"criteria": {"crafting_table": "2026-12-10 01:02:03 +0000"}, "done": True}
            path = Path(goals.advancements_path(str(WORLD)))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(adv))
        return super().step(code, programs)


def unit_tests():
    assert goals.offline_uuid("bot") == "67128b5b-2e6b-3ad1-baa0-1b937b03e5c5"
    d = Path(tempfile.mkdtemp())
    try:
        assert goals.read_advancements(str(d)) == {}
        p = Path(goals.advancements_path(str(d)))
        p.parent.mkdir(parents=True)
        p.write_text(json.dumps({
            "minecraft:recipes/misc/stick": {"criteria": {"x": "2026-12-10 01:00:00 +0000"}, "done": True},
            "minecraft:story/root": {"criteria": {"a": "2026-12-10 01:00:00 +0000", "b": "2026-12-10 02:00:00 +0000"}, "done": True},
            "minecraft:story/mine_stone": {"criteria": {}, "done": False},
            "DataVersion": 3105,
        }))
        done = goals.read_advancements(str(d))
        assert done == {"minecraft:story/root": "2026-12-10T02:00:00+00:00"}, done
        assert goals.next_goal(done)[0] == "minecraft:story/mine_stone"
        text = goals.render_goal(done)
        assert 'Goal: unlock the advancement "Stone Age"' in text and "unlocked so far: Minecraft" in text, text
        p.write_text('{"minecraft:story/root": {"crit')  # server caught mid-write
        assert goals.read_advancements(str(d), attempts=2) is None
        all_done = {g[0]: "" for g in goals.GOALS}
        assert goals.next_goal(all_done) is None and "all goal advancements are unlocked" in goals.render_goal(all_done)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    tracker_tests()
    critic_delta_tests()


def tracker_tests():
    ids = [g[0] for g in goals.GOALS]
    # skip_iters=0: strict order, the goal stays however long it takes
    t = goals.GoalTracker(0)
    assert t.choose({}, 0)[0] == ids[0] and t.choose({}, 500)[0] == ids[0] and not t.skips
    # skipping: after 30 iterations on Minecraft it is set aside and Stone Age comes next
    t = goals.GoalTracker(30)
    assert t.choose({}, 0)[0] == ids[0]
    assert t.choose({}, 29)[0] == ids[0]
    assert t.choose({}, 30)[0] == ids[1] and t.skipped == [ids[0]], t.state()
    assert t.skips == [{"goal": ids[0], "iteration": 30, "after_iterations": 30}], t.skips
    text = goals.render_goal({}, t.skipped)
    assert 'unlock the advancement "Stone Age"' in text and "Set aside for now" in text and "Minecraft" in text, text
    # the budget restarts for the new goal
    assert t.choose({}, 59)[0] == ids[1] and t.choose({}, 60)[0] == ids[2]
    # unlocking a set-aside goal later removes it from the list
    assert t.choose({ids[0]: ""}, 61)[0] == ids[2] and t.skipped == [ids[1]], t.state()
    # when every remaining goal has been set aside they all come back, starting from the first
    last = {g: "" for g in ids[:-1]}
    t = goals.GoalTracker(10)
    assert t.choose(last, 0)[0] == ids[-1]
    assert t.choose(last, 10)[0] == ids[-1] and t.skipped == [] and t.since == 10, t.state()
    assert t.choose(last, 19)[0] == ids[-1] and t.choose(last, 20)[0] == ids[-1] and len(t.skips) == 2
    assert t.choose({g: "" for g in ids}, 21) is None
    # the state survives a save/load (resume)
    t2 = goals.GoalTracker(30, json.loads(json.dumps(t.state())))
    assert t2.state() == t.state()
    # resumed with skipping off: the strict order applies again
    t = goals.GoalTracker(30)
    t.choose({}, 0); t.choose({}, 30)
    assert t.skipped == [ids[0]]
    assert goals.GoalTracker(0, t.state()).choose({}, 31)[0] == ids[0]


def critic_delta_tests():
    from voyager.agents.critic import CriticAgent

    base = {"position": {"x": 0.5, "y": 70.0, "z": 0.5}, "inventory": {"cobblestone": 90, "coal": 2, "stone": 3}}
    text = CriticAgent.render_changes(base, {"x": 3.5, "y": 66.0, "z": 4.5}, {"cobblestone": 95, "stone": 3, "raw_iron": 1})
    assert "y 70.0 -> 66.0 (moved down 4 blocks), 5 blocks horizontally" in text, text
    assert "Items gained: cobblestone +5, raw_iron +1" in text, text
    assert "Items used or lost: coal -2" in text, text
    text = CriticAgent.render_changes(base, {"x": 0.5, "y": 70.4, "z": 0.5}, dict(base["inventory"]))
    assert "(same height)" in text and "Items gained: none" in text and "used or lost: none" in text, text


def run(work: Path, name: str, extra: list[str]):
    import voyager.voyager as vv
    import run_voyager

    vv.VoyagerEnv = ServerEnv
    run_dir = work / name
    os.environ["VOYAGER_LLM_LOG"] = str(run_dir / "llm_calls.jsonl")
    run_voyager.main(["--model", "fake-chat", "--run-dir", str(run_dir), "--max-iterations", "3"] + extra)
    # the budget is a hard cap: a task still running at the limit stops there
    iterations = json.loads((run_dir / "result.json").read_text())["iterations"]
    assert iterations <= 3, (name, iterations)
    return run_dir


def main() -> int:
    unit_tests()
    server = ThreadingHTTPServer(("127.0.0.1", 0), S.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    os.environ.update({"VOYAGER_LLM_BASE_URL": f"http://127.0.0.1:{server.server_address[1]}/v1",
                       "VOYAGER_EMBED_MODEL": "fake-embed"})
    for k in ("VOYAGER_GOAL", "VOYAGER_MC_WORLD_DIR", "VOYAGER_LESSONS", "VOYAGER_GOAL_SKIP_ITERS",
              "VOYAGER_CRITIC_DELTA", "VOYAGER_CRITIC_CHECK", "VOYAGER_ACTION_RULES", "VOYAGER_QA_GOAL",
              "VOYAGER_QA_NO_THINK", "VOYAGER_CURRICULUM_RULES"):
        os.environ.pop(k, None)
    work = Path(tempfile.mkdtemp(prefix="voyager-goal-"))
    try:
        # Without --goal and without a world dir: upstream behaviour, no /save-all, no goal text.
        CURRICULUM_MESSAGES.clear(); SAVES.clear(); CRITIC_MESSAGES.clear()
        off = run(work, "off", [])
        assert not SAVES, SAVES
        assert CRITIC_MESSAGES and all("Changes since the task started" not in m for m in CRITIC_MESSAGES)
        meta = json.loads((off / "run_meta.jsonl").read_text().splitlines()[0])
        assert meta["critic_delta"] is False and meta["goal_skip_iters"] == 0, meta
        assert CURRICULUM_MESSAGES and all("Goal:" not in h for _, h in CURRICULUM_MESSAGES)
        assert all("discover as many diverse things" in s for s, _ in CURRICULUM_MESSAGES)
        res = json.loads((off / "result.json").read_text())
        assert res["advancements"] == {} and res["tech_tree_unlocked"] == [], res

        # Goal mode.
        shutil.rmtree(WORLD / "advancements", ignore_errors=True)
        CURRICULUM_MESSAGES.clear(); SAVES.clear()
        on = run(work, "on", ["--goal", "--mc-world-dir", str(WORLD)])
        meta = json.loads((on / "run_meta.jsonl").read_text().splitlines()[0])
        assert meta["goal"] is True and meta["mc_world_dir"] == str(WORLD), meta
        assert SAVES, "goal mode never asked the server to save"
        assert all("unlock Minecraft advancements" in s for s, _ in CURRICULUM_MESSAGES)
        # The first task (mine a log) unlocks story/root, so the next goal shown is Stone Age.
        humans = [h for _, h in CURRICULUM_MESSAGES]
        assert humans and 'Goal: unlock the advancement "Stone Age"' in humans[-1], humans[-1]
        assert "Advancements unlocked so far: Minecraft" in humans[-1], humans[-1]
        res = json.loads((on / "result.json").read_text())
        assert list(res["advancements"]) == ["minecraft:story/root"], res
        assert res["tech_tree_unlocked"] == ["minecraft:story/root"], res
        iters = json.loads((on / "ckpt" / "goal" / "advancement_iterations.json").read_text())
        assert iters == {"minecraft:story/root": 1}, iters  # credited to the attempt that unlocked it
        assert res["goal_skips"] == [], res
        state = json.loads((on / "ckpt" / "goal" / "goal_state.json").read_text())
        assert state["current"] == "minecraft:story/mine_stone", state

        # Critic delta and goal skipping on: the critic sees the change (the fake bot mines a log),
        # and with a 1-iteration budget Stone Age is set aside on the next pick.
        shutil.rmtree(WORLD / "advancements", ignore_errors=True)
        CURRICULUM_MESSAGES.clear(); SAVES.clear(); CRITIC_MESSAGES.clear()
        both = run(work, "both", ["--goal", "--mc-world-dir", str(WORLD), "--critic-delta",
                                  "--goal-skip-iters", "1"])
        meta = json.loads((both / "run_meta.jsonl").read_text().splitlines()[0])
        assert meta["critic_delta"] is True and meta["goal_skip_iters"] == 1, meta
        assert CRITIC_MESSAGES and all("Changes since the task started" in m for m in CRITIC_MESSAGES)
        assert any("Items gained: oak_log +1" in m for m in CRITIC_MESSAGES), CRITIC_MESSAGES[0]
        res = json.loads((both / "result.json").read_text())
        assert res["goal_skips"] and res["goal_skips"][0]["goal"] == "minecraft:story/mine_stone", res
        assert any("Set aside for now" in h for _, h in CURRICULUM_MESSAGES)
        try:
            run(work, "bad", ["--goal-skip-iters", "5"])
            raise AssertionError("goal skipping without goal mode should be refused")
        except ValueError:
            pass

        # Every fix flag on: the run still completes, the flags are recorded, the action agent
        # gets the delta rule, and the task check agrees with the fake critic (a log was gained).
        assert all("12) The task is judged" not in s for s in ACTION_SYSTEMS)
        assert CRITIC_SYSTEMS and all("Changes since the task started:" not in s for s in CRITIC_SYSTEMS)
        shutil.rmtree(WORLD / "advancements", ignore_errors=True)
        CURRICULUM_MESSAGES.clear(); SAVES.clear(); CRITIC_MESSAGES.clear(); ACTION_SYSTEMS.clear()
        CRITIC_SYSTEMS.clear()
        fixes = run(work, "fixes", ["--goal", "--mc-world-dir", str(WORLD), "--critic-delta",
                                    "--critic-check", "--action-rules", "--qa-goal", "--qa-no-think",
                                    "--curriculum-rules"])
        meta = json.loads((fixes / "run_meta.jsonl").read_text().splitlines()[0])
        for k in ("critic_check", "action_rules", "qa_goal", "qa_no_think", "curriculum_rules"):
            assert meta[k] is True, (k, meta)
        assert ACTION_SYSTEMS and all("12) The task is judged" in s for s in ACTION_SYSTEMS)
        assert CRITIC_SYSTEMS and all("Changes since the task started:" in s for s in CRITIC_SYSTEMS)
        assert all("9) Propose only a task" in s for s, _ in CURRICULUM_MESSAGES)
        assert CURRICULUM_MESSAGES and all("Failed tasks that are too hard" not in s + h
                                           for s, h in CURRICULUM_MESSAGES)
        assert all("instead of avoiding it)" in h for _, h in CURRICULUM_MESSAGES)
        res = json.loads((fixes / "result.json").read_text())
        assert list(res["advancements"]) == ["minecraft:story/root"], res
        for flag in ("--qa-goal", "--curriculum-rules"):
            try:
                run(work, "bad2", [flag])
                raise AssertionError(f"{flag} without goal mode should be refused")
            except ValueError:
                pass
        print(f"GOAL TEST PASSED: {len(SAVES)} saves, unlocked at iteration {iters['minecraft:story/root']}")
        return 0
    finally:
        server.shutdown()
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(WORLD, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
