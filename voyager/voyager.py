import copy
import json
import os
import time
from typing import Dict

import voyager.utils as U
from . import goals
from .env import VoyagerEnv

from .agents import ActionAgent
from .agents import CriticAgent
from .agents import CurriculumAgent
from .agents import SkillManager
from .agents import LessonMemory
from .agents.task_check import TaskCheck


# TODO: remove event memory
class Voyager:
    def __init__(
        self,
        mc_port: int = None,
        mc_host: str = None,
        azure_login: Dict[str, str] = None,
        server_port: int = 3000,
        openai_api_key: str = None,
        env_wait_ticks: int = 20,
        env_request_timeout: int = 600,
        max_iterations: int = 160,
        reset_placed_if_failed: bool = False,
        action_agent_model_name: str = "gpt-4",
        action_agent_temperature: float = 0,
        action_agent_task_max_retries: int = 4,
        action_agent_show_chat_log: bool = True,
        action_agent_show_execution_error: bool = True,
        curriculum_agent_model_name: str = "gpt-4",
        curriculum_agent_temperature: float = 0,
        curriculum_agent_qa_model_name: str = "gpt-3.5-turbo",
        curriculum_agent_qa_temperature: float = 0,
        curriculum_agent_warm_up: Dict[str, int] = None,
        curriculum_agent_core_inventory_items: str = r".*_log|.*_planks|stick|crafting_table|furnace"
        r"|cobblestone|dirt|coal|.*_pickaxe|.*_sword|.*_axe",
        curriculum_agent_mode: str = "auto",
        critic_agent_model_name: str = "gpt-4",
        critic_agent_temperature: float = 0,
        critic_agent_mode: str = "auto",
        skill_manager_model_name: str = "gpt-3.5-turbo",
        skill_manager_temperature: float = 0,
        skill_manager_retrieval_top_k: int = 5,
        openai_api_request_timeout: int = 240,
        ckpt_dir: str = "ckpt",
        skill_library_dir: str = None,
        resume: bool = False,
        lesson_memory: bool = False,
        lesson_model_name: str = None,
        lesson_retrieval_top_k: int = 3,
        goal_mode: bool = False,
        goal_skip_iters: int = 0,
        mc_world_dir: str = None,
        critic_delta: bool = False,
        critic_check: bool = False,
        action_rules: bool = False,
        qa_goal: bool = False,
        qa_no_think: bool = False,
        curriculum_rules: bool = False,
    ):
        """
        The main class for Voyager.
        Action agent is the iterative prompting mechanism in paper.
        Curriculum agent is the automatic curriculum in paper.
        Critic agent is the self-verification in paper.
        Skill manager is the skill library in paper.
        :param mc_port: minecraft in-game port
        :param mc_host: minecraft server host (default: $MC_HOST or localhost)
        :param azure_login: minecraft login config
        :param server_port: mineflayer port
        :param openai_api_key: openai api key
        :param env_wait_ticks: how many ticks at the end each step will wait, if you found some chat log missing,
        you should increase this value
        :param env_request_timeout: how many seconds to wait for each step, if the code execution exceeds this time,
        python side will terminate the connection and need to be resumed
        :param reset_placed_if_failed: whether to reset placed blocks if failed, useful for building task
        :param action_agent_model_name: action agent model name
        :param action_agent_temperature: action agent temperature
        :param action_agent_task_max_retries: how many times to retry if failed
        :param curriculum_agent_model_name: curriculum agent model name
        :param curriculum_agent_temperature: curriculum agent temperature
        :param curriculum_agent_qa_model_name: curriculum agent qa model name
        :param curriculum_agent_qa_temperature: curriculum agent qa temperature
        :param curriculum_agent_warm_up: info will show in curriculum human message
        if completed task larger than the value in dict, available keys are:
        {
            "context": int,
            "biome": int,
            "time": int,
            "other_blocks": int,
            "nearby_entities": int,
            "health": int,
            "hunger": int,
            "position": int,
            "equipment": int,
            "chests": int,
            "optional_inventory_items": int,
        }
        :param curriculum_agent_core_inventory_items: only show these items in inventory before optional_inventory_items
        reached in warm up
        :param curriculum_agent_mode: "auto" for automatic curriculum, "manual" for human curriculum
        :param critic_agent_model_name: critic agent model name
        :param critic_agent_temperature: critic agent temperature
        :param critic_agent_mode: "auto" for automatic critic ,"manual" for human critic
        :param skill_manager_model_name: skill manager model name
        :param skill_manager_temperature: skill manager temperature
        :param skill_manager_retrieval_top_k: how many skills to retrieve for each task
        :param openai_api_request_timeout: how many seconds to wait for openai api
        :param ckpt_dir: checkpoint dir
        :param skill_library_dir: skill library dir
        :param resume: whether to resume from checkpoint
        :param lesson_memory: after a failed or retried task, write lessons from its errors and show
        relevant ones to the action agent in later tasks (see voyager/agents/lessons.py); off by default
        :param lesson_model_name: model that writes lessons (default: the action agent's model)
        :param lesson_retrieval_top_k: how many lessons to show per task
        :param goal_mode: the curriculum works toward the next advancement in voyager/goals.py GOALS,
        read from the game's advancement record before each task; off by default
        :param goal_skip_iters: goal mode only: set a goal aside after this many iterations without
        unlocking it (see goals.GoalTracker); 0 keeps the strict order
        :param mc_world_dir: the server's world directory as seen by this process (read only);
        needed for goal mode and for the final advancement score
        :param critic_delta: also show the critic what changed since the task started (height and
        item counts, see CriticAgent.render_changes); off by default
        :param critic_check: overrule the critic's success when the game shows the task added
        nothing (see voyager/agents/task_check.py); with critic_delta, also give the critic rules
        to judge by the changes (CriticAgent._DELTA_RULES); off by default
        :param action_rules: action agent code rules 12-14 (ActionAgent._ACTION_RULES); off by default
        :param qa_goal: goal mode only: the curriculum's question step sees the goal and asks
        about what it needs (CurriculumAgent._QA_RULES)
        :param qa_no_think: ask the server not to think for the curriculum questions and answers
        :param curriculum_rules: goal mode only: planning rules 9-11 (CurriculumAgent._PLAN_RULES),
        and failed tasks shown as "try another way", not as "too hard"
        """
        if goal_mode and not mc_world_dir:
            raise ValueError("goal_mode needs mc_world_dir to read the bot's advancements")
        if goal_skip_iters and not goal_mode:
            raise ValueError("goal_skip_iters only applies in goal mode")
        if goal_skip_iters < 0:
            raise ValueError("goal_skip_iters must be 0 (off) or positive")
        if (qa_goal or curriculum_rules) and not goal_mode:
            raise ValueError("qa_goal and curriculum_rules only apply in goal mode")
        self.critic_delta = critic_delta
        self.task_check = TaskCheck() if critic_check else None
        if self.task_check is not None and not self.task_check.ready:
            print(f"\033[31mTask check disabled: minecraft-data not found {self.task_check.checker.missing}\033[0m")
        self.task_baseline = None
        self.task_start = None
        self.attempt_start = None
        self.mc_world_dir = mc_world_dir
        self.ckpt_dir = ckpt_dir
        # init env
        self.env = VoyagerEnv(
            mc_port=mc_port,
            mc_host=mc_host,
            azure_login=azure_login,
            server_port=server_port,
            request_timeout=env_request_timeout,
        )
        self.env_wait_ticks = env_wait_ticks
        self.reset_placed_if_failed = reset_placed_if_failed
        self.max_iterations = max_iterations

        # API key for the OpenAI-compatible endpoint (see voyager/llm.py).
        # Local servers such as Ollama ignore it, so it is optional.
        if openai_api_key:
            os.environ["VOYAGER_LLM_API_KEY"] = openai_api_key

        # init agents
        self.action_agent = ActionAgent(
            model_name=action_agent_model_name,
            temperature=action_agent_temperature,
            request_timout=openai_api_request_timeout,
            ckpt_dir=ckpt_dir,
            resume=resume,
            chat_log=action_agent_show_chat_log,
            execution_error=action_agent_show_execution_error,
            action_rules=action_rules,
        )
        self.action_agent_task_max_retries = action_agent_task_max_retries
        self.curriculum_agent = CurriculumAgent(
            model_name=curriculum_agent_model_name,
            temperature=curriculum_agent_temperature,
            qa_model_name=curriculum_agent_qa_model_name,
            qa_temperature=curriculum_agent_qa_temperature,
            request_timout=openai_api_request_timeout,
            ckpt_dir=ckpt_dir,
            resume=resume,
            mode=curriculum_agent_mode,
            warm_up=curriculum_agent_warm_up,
            core_inventory_items=curriculum_agent_core_inventory_items,
            goal_mode=goal_mode,
            qa_goal=qa_goal,
            qa_no_think=qa_no_think,
            curriculum_rules=curriculum_rules,
        )
        # advancement id -> iteration when it was first seen (goal mode reads it before each task)
        self.advancement_iters_path = f"{ckpt_dir}/goal/advancement_iterations.json"
        self.advancement_iters = (
            U.load_json(self.advancement_iters_path)
            if resume and os.path.exists(self.advancement_iters_path)
            else {}
        )
        self._advancements_seen = {}
        self.goal_state_path = f"{ckpt_dir}/goal/goal_state.json"
        self.goal_tracker = goals.GoalTracker(
            skip_iters=goal_skip_iters,
            state=U.load_json(self.goal_state_path)
            if resume and os.path.exists(self.goal_state_path)
            else None,
        )
        self.critic_agent = CriticAgent(
            model_name=critic_agent_model_name,
            temperature=critic_agent_temperature,
            request_timout=openai_api_request_timeout,
            mode=critic_agent_mode,
            delta_rules=critic_check and critic_delta,
        )
        self.skill_manager = SkillManager(
            model_name=skill_manager_model_name,
            temperature=skill_manager_temperature,
            retrieval_top_k=skill_manager_retrieval_top_k,
            request_timout=openai_api_request_timeout,
            ckpt_dir=skill_library_dir if skill_library_dir else ckpt_dir,
            resume=True if resume or skill_library_dir else False,
        )
        self.lesson_memory = (
            LessonMemory(
                model_name=lesson_model_name or action_agent_model_name,
                temperature=action_agent_temperature,
                request_timout=openai_api_request_timeout,
                ckpt_dir=ckpt_dir,
                resume=resume,
                retrieval_top_k=lesson_retrieval_top_k,
            )
            if lesson_memory
            else None
        )
        self.recorder = U.EventRecorder(ckpt_dir=ckpt_dir, resume=resume)
        self.resume = resume

        # init variables for rollout
        self.action_agent_rollout_num_iter = -1
        self.task = None
        self.context = ""
        self.messages = None
        self.conversations = []
        self.last_events = None
        # per-task feedback for lesson memory, and the lessons shown for this task
        self.attempts = []
        self.task_lessons = []
        self.lessons_text = ""

    @staticmethod
    def _attempt_record(events, code, critique=""):
        errors, chat, inventory = [], [], None
        for event_type, event in events:
            if event_type == "onError":
                errors.append(event["onError"])
            elif event_type == "onChat":
                chat.append(event["onChat"])
            elif event_type == "observe":
                inventory = event["inventory"]
        return {"code": code, "errors": errors, "chat": chat, "critique": critique, "inventory": inventory}

    def reset(self, task, context="", reset_env=True):
        self.action_agent_rollout_num_iter = 0
        self.task = task
        self.context = context
        if reset_env:
            self.env.reset(
                options={
                    "mode": "soft",
                    "wait_ticks": self.env_wait_ticks,
                }
            )
        difficulty = (
            "easy" if len(self.curriculum_agent.completed_tasks) > 15 else "peaceful"
        )
        # step to peek an observation
        events = self.env.step(
            "bot.chat(`/time set ${getNextTime()}`);\n"
            + f"bot.chat('/difficulty {difficulty}');"
        )
        # the state at the start of the task: shown to the critic with critic_delta,
        # compared by the task check with critic_check
        start = {
            "position": dict(events[-1][1]["status"]["position"]),
            "inventory": dict(events[-1][1]["inventory"] or {}),
        }
        self.task_baseline = start if self.critic_delta else None
        self.task_start = start if self.task_check is not None else None
        self.attempt_start = None  # the state after the previous attempt of this task
        skills =self.skill_manager.retrieve_skills(query=self.context)
        print(
            f"\033[33mRender Action Agent system message with {len(skills)} skills\033[0m"
        )
        self.attempts = []
        self.task_lessons = []
        self.lessons_text = ""
        if self.lesson_memory:
            self.task_lessons = self.lesson_memory.retrieve(
                query=f"{self.task}\n{self.context}"
            )
            self.lessons_text = self.lesson_memory.render(self.task_lessons)
            print(f"\033[36mLesson Memory showing {self.task_lessons}\033[0m")
        system_message = self.action_agent.render_system_message(skills=skills)
        human_message = self.action_agent.render_human_message(
            events=events,
            code="",
            task=self.task,
            context=context,
            critique="",
            lessons=self.lessons_text,
        )
        self.messages = [system_message, human_message]
        print(
            f"\033[32m****Action Agent human message****\n{human_message.content}\033[0m"
        )
        assert len(self.messages) == 2
        self.conversations = []
        return self.messages

    def close(self):
        self.env.close()

    def step(self):
        if self.action_agent_rollout_num_iter < 0:
            raise ValueError("Agent must be reset before stepping")
        ai_message = self.action_agent.llm(self.messages)
        print(f"\033[34m****Action Agent ai message****\n{ai_message.content}\033[0m")
        self.conversations.append(
            (self.messages[0].content, self.messages[1].content, ai_message.content)
        )
        parsed_result = self.action_agent.process_ai_message(message=ai_message)
        success = False
        if isinstance(parsed_result, dict):
            code = parsed_result["program_code"] + "\n" + parsed_result["exec_code"]
            events = self.env.step(
                code,
                programs=self.skill_manager.programs,
            )
            self.recorder.record(events, self.task)
            self.action_agent.update_chest_memory(events[-1][1]["nearbyChests"])
            success, critique = self.critic_agent.check_task_success(
                events=events,
                task=self.task,
                context=self.context,
                chest_observation=self.action_agent.render_chest_observation(),
                max_retries=5,
                baseline=self.task_baseline,
            )
            if self.task_check is not None:
                now = {
                    "position": dict(events[-1][1]["status"]["position"]),
                    "inventory": dict(events[-1][1]["inventory"] or {}),
                }
                if success:
                    overruled = self.task_check.check(
                        self.task,
                        self.task_start,
                        now["position"],
                        now["inventory"],
                        attempt_start=self.attempt_start,
                    )
                    if overruled:
                        print(f"\033[31mTask check overrules the critic: {overruled}\033[0m")
                        success, critique = False, overruled
                self.attempt_start = now

            if self.reset_placed_if_failed and not success:
                # revert all the placing event in the last step
                blocks = []
                positions = []
                for event_type, event in events:
                    if event_type == "onSave" and event["onSave"].endswith("_placed"):
                        block = event["onSave"].split("_placed")[0]
                        position = event["status"]["position"]
                        blocks.append(block)
                        positions.append(position)
                new_events = self.env.step(
                    f"await givePlacedItemBack(bot, {U.json_dumps(blocks)}, {U.json_dumps(positions)})",
                    programs=self.skill_manager.programs,
                )
                events[-1][1]["inventory"] = new_events[-1][1]["inventory"]
                events[-1][1]["voxels"] = new_events[-1][1]["voxels"]
            new_skills = self.skill_manager.retrieve_skills(
                query=self.context
                + "\n\n"
                + self.action_agent.summarize_chatlog(events)
            )
            system_message = self.action_agent.render_system_message(skills=new_skills)
            human_message = self.action_agent.render_human_message(
                events=events,
                code=parsed_result["program_code"],
                task=self.task,
                context=self.context,
                critique=critique,
                lessons=self.lessons_text,
            )
            self.attempts.append(
                self._attempt_record(events, parsed_result["program_code"], critique)
            )
            self.last_events = copy.deepcopy(events)
            self.messages = [system_message, human_message]
        else:
            assert isinstance(parsed_result, str)
            self.attempts.append(
                {"code": "", "errors": [parsed_result], "chat": [], "critique": "", "inventory": None}
            )
            self.recorder.record([], self.task)
            print(f"\033[34m{parsed_result} Trying again!\033[0m")
        assert len(self.messages) == 2
        self.action_agent_rollout_num_iter += 1
        done = (
            self.action_agent_rollout_num_iter >= self.action_agent_task_max_retries
            or success
        )
        info = {
            "task": self.task,
            "success": success,
            "conversations": self.conversations,
        }
        if success:
            assert (
                "program_code" in parsed_result and "program_name" in parsed_result
            ), "program and program_name must be returned when success"
            info["program_code"] = parsed_result["program_code"]
            info["program_name"] = parsed_result["program_name"]
        else:
            print(
                f"\033[32m****Action Agent human message****\n{self.messages[-1].content}\033[0m"
            )
        return self.messages, 0, done, info

    def rollout(self, *, task, context, reset_env=True):
        self.reset(task=task, context=context, reset_env=reset_env)
        while True:
            messages, reward, done, info = self.step()
            # Upstream reads nothing until the next task and checks the limit only between tasks,
            # so an advancement got the iteration of the task's last attempt, and the last task
            # could run up to 3 attempts past max_iterations. Runs are compared by the iteration
            # of each advancement within a fixed budget, so both are counted per attempt here.
            if self.mc_world_dir:
                self.read_advancements(save=True)
            if not done and self.recorder.iteration >= self.max_iterations:
                print("\033[35mIteration limit reached during the task; it stops here\033[0m")
                done = True
            if done:
                break
        return messages, reward, done, info

    def learn(self, reset_env=True):
        if self.resume:
            # keep the inventory
            self.env.reset(
                options={
                    "mode": "soft",
                    "wait_ticks": self.env_wait_ticks,
                }
            )
        else:
            # clear the inventory
            self.env.reset(
                options={
                    "mode": "hard",
                    "wait_ticks": self.env_wait_ticks,
                }
            )
            self.resume = True
        self.last_events = self.env.step("")

        while True:
            if self.recorder.iteration >= self.max_iterations:
                print("Iteration limit reached")
                break
            if self.curriculum_agent.goal_mode:
                done = self.read_advancements(save=True)
                skipped_before = len(self.goal_tracker.skips)
                goal = self.goal_tracker.choose(done, self.recorder.iteration)
                U.f_mkdir(os.path.dirname(self.goal_state_path))
                U.dump_json(self.goal_tracker.state(), self.goal_state_path)
                for skip in self.goal_tracker.skips[skipped_before:]:
                    print(f"\033[35mGoal set aside after {skip['after_iterations']} iterations: {skip['goal']}\033[0m")
                if goal is None:
                    print("\033[35mAll goal advancements unlocked\033[0m")
                    break
                self.curriculum_agent.goal_text = goals.render_goal(done, self.goal_tracker.skipped)
            task, context = self.curriculum_agent.propose_next_task(
                events=self.last_events,
                chest_observation=self.action_agent.render_chest_observation(),
                max_retries=5,
            )
            print(
                f"\033[35mStarting task {task} for at most {self.action_agent_task_max_retries} times\033[0m"
            )
            self.attempts, self.task_lessons, self.lessons_text = [], [], ""
            try:
                messages, reward, done, info = self.rollout(
                    task=task,
                    context=context,
                    reset_env=reset_env,
                )
            except Exception as e:
                time.sleep(3)  # wait for mineflayer to exit
                info = {
                    "task": task,
                    "success": False,
                }
                # Upstream drops this silently; keep it so lesson memory can learn from
                # timeouts (e.g. the bot stuck for env_request_timeout seconds) and crashes.
                self.attempts.append(
                    {"code": "", "errors": [], "chat": [], "critique": "", "inventory": None,
                     "terminated": f"{type(e).__name__}: {e}"}
                )
                # reset bot status here
                self.last_events = self.env.reset(
                    options={
                        "mode": "hard",
                        "wait_ticks": self.env_wait_ticks,
                        "inventory": self.last_events[-1][1]["inventory"],
                        "equipment": self.last_events[-1][1]["status"]["equipment"],
                        "position": self.last_events[-1][1]["status"]["position"],
                    }
                )
                # use red color background to print the error
                print("Your last round rollout terminated due to error:")
                print(f"\033[41m{e}\033[0m")

            if info["success"]:
                self.skill_manager.add_new_skill(info)

            if self.lesson_memory:
                self._update_lessons(task, info["success"])

            self.curriculum_agent.update_exploration_progress(info)
            print(
                f"\033[35mCompleted tasks: {', '.join(self.curriculum_agent.completed_tasks)}\033[0m"
            )
            print(
                f"\033[35mFailed tasks: {', '.join(self.curriculum_agent.failed_tasks)}\033[0m"
            )

        return {
            "completed_tasks": self.curriculum_agent.completed_tasks,
            "failed_tasks": self.curriculum_agent.failed_tasks,
            "skills": self.skill_manager.skills,
        }

    def read_advancements(self, save=True):
        """The bot's completed advancements from the game's own record ({} without mc_world_dir).

        With save=True the bot first runs /save-all (it is an operator), because the server
        writes advancement files only when it saves. New ones get the current iteration.
        """
        if not self.mc_world_dir:
            return {}
        if save:
            path = goals.advancements_path(self.mc_world_dir)
            before = os.path.getmtime(path) if os.path.exists(path) else None
            try:
                self.env.step("bot.chat('/save-all');")
            except Exception as e:  # scoring must never stop a run
                print(f"\033[41mCould not save the world before reading advancements: {e}\033[0m")
            # the command runs on the server asynchronously: wait (up to 5 s) for the file to change
            deadline = time.time() + 5
            while time.time() < deadline:
                now = os.path.getmtime(path) if os.path.exists(path) else None
                if now is not None and now != before:
                    time.sleep(0.2)  # let the write finish
                    break
                time.sleep(0.2)
        read = goals.read_advancements(self.mc_world_dir)
        if read is None:
            print("\033[41mAdvancement file unreadable; keeping the last known advancements\033[0m")
        # Advancements are never revoked in a run, so merge: a stale or partial read cannot lose any.
        done = {k: "" for k in self.advancement_iters}
        done.update(self._advancements_seen)
        done.update(read or {})
        self._advancements_seen = done
        new = [k for k in done if k not in self.advancement_iters]
        for k in new:
            self.advancement_iters[k] = self.recorder.iteration
        if new:
            print(f"\033[35mAdvancements unlocked: {new}\033[0m")
            U.f_mkdir(os.path.dirname(self.advancement_iters_path))
            U.dump_json(self.advancement_iters, self.advancement_iters_path)
        return done

    def _update_lessons(self, task, success):
        """Score the lessons shown for this task, then reflect if it failed or needed retries."""
        iteration = self.recorder.iteration
        try:
            self.lesson_memory.record_outcome(self.task_lessons, success, task, iteration)
            if not success or len(self.attempts) > 1:
                self.lesson_memory.reflect(task, self.attempts, success, iteration)
        except Exception as e:  # lesson memory must never stop a run
            print(f"\033[41mLesson Memory error (ignored): {type(e).__name__}: {e}\033[0m")

    def decompose_task(self, task):
        if not self.last_events:
            self.last_events = self.env.reset(
                options={
                    "mode": "hard",
                    "wait_ticks": self.env_wait_ticks,
                }
            )
        return self.curriculum_agent.decompose_task(task, self.last_events)

    def inference(self, task=None, sub_goals=[], reset_mode="hard", reset_env=True):
        if not task and not sub_goals:
            raise ValueError("Either task or sub_goals must be provided")
        if not sub_goals:
            sub_goals = self.decompose_task(task)
        self.env.reset(
            options={
                "mode": reset_mode,
                "wait_ticks": self.env_wait_ticks,
            }
        )
        self.curriculum_agent.completed_tasks = []
        self.curriculum_agent.failed_tasks = []
        self.last_events = self.env.step("")
        while self.curriculum_agent.progress < len(sub_goals):
            next_task = sub_goals[self.curriculum_agent.progress]
            context = self.curriculum_agent.get_task_context(next_task)
            print(
                f"\033[35mStarting task {next_task} for at most {self.action_agent_task_max_retries} times\033[0m"
            )
            messages, reward, done, info = self.rollout(
                task=next_task,
                context=context,
                reset_env=reset_env,
            )
            self.curriculum_agent.update_exploration_progress(info)
            print(
                f"\033[35mCompleted tasks: {', '.join(self.curriculum_agent.completed_tasks)}\033[0m"
            )
            print(
                f"\033[35mFailed tasks: {', '.join(self.curriculum_agent.failed_tasks)}\033[0m"
            )
