"""Offline tests of the goal-run fixes: task check, delta rule, QA goal, QA without thinking,
failed tasks shown as "try another way". The end-to-end run with every flag is in goal_test.py.
Run with:  python tests/fixes_test.py   (needs the image's node_modules for minecraft-data)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from voyager.agents.task_check import TaskCheck  # noqa: E402


def pos(y):
    return {"x": 0.5, "y": float(y), "z": 0.5}


def task_check_tests():
    tc = TaskCheck()
    assert tc.checker.items, tc.checker.missing

    def chk(task, before, after, y0=70, y1=70):
        return tc.check(task, {"position": pos(y0), "inventory": before}, pos(y1), after)

    fail = lambda r: r is not None and r.startswith("Game check")  # noqa: E731
    # the false positives seen in the qwen runs: enough already, nothing gained
    assert fail(chk("Mine 4 coal_ore", {"coal": 7}, {"coal": 7}))
    assert chk("Mine 4 coal_ore", {"coal": 7}, {"coal": 9}) is None  # partial: left to the critic
    assert fail(chk("Mine 10 cobblestone", {"cobblestone": 90}, {"cobblestone": 90}))
    assert fail(chk("Mine 30 stone", {"cobblestone": 90}, {"cobblestone": 90}))
    assert chk("Mine 5 stone blocks", {"cobblestone": 80}, {"cobblestone": 85}) is None
    assert chk("Mine 3 stone", {}, {"stone": 3}) is None
    # ores count by what they drop
    assert chk("Mine 5 iron_ore with stone_pickaxe", {}, {"raw_iron": 5}) is None
    assert fail(chk("Mine 5 iron_ore with stone_pickaxe", {"raw_iron": 2}, {"raw_iron": 2}))
    assert chk("Mine 1 diamond ore", {}, {"diamond": 1}) is None
    assert chk("Mine 1 deepslate_diamond_ore", {}, {"diamond": 1}) is None
    # logs: any kind for a generic name, the named kind otherwise
    assert chk("Mine 1 wood log", {}, {"spruce_log": 1}) is None
    assert chk("Mine 2 oak log", {}, {"oak_log": 2}) is None
    assert fail(chk("Mine 2 oak log", {}, {"birch_log": 2}))
    assert chk("Mine 3 logs", {}, {"birch_log": 3}) is None
    # crafting and smelting
    assert fail(chk("Craft 1 crafting table", {"spruce_planks": 8}, {"spruce_planks": 8}))
    assert chk("Craft 1 crafting table", {"spruce_planks": 8}, {"spruce_planks": 4, "crafting_table": 1}) is None
    assert chk("Craft 4 spruce planks", {"spruce_log": 1}, {"spruce_planks": 4}) is None
    assert chk("Craft 3 sticks", {}, {"stick": 4}) is None
    assert fail(chk("Craft 3 sticks", {"stick": 8}, {"stick": 8}))
    assert chk("Smelt 6 raw iron", {"raw_iron": 6}, {"iron_ingot": 6}) is None
    assert fail(chk("Smelt 6 raw iron", {"raw_iron": 6, "iron_ingot": 3}, {"raw_iron": 6, "iron_ingot": 3}))
    assert chk("Smelt 3 iron ingots", {}, {"iron_ingot": 3}) is None
    assert chk("Cook 2 beef", {"beef": 2}, {"cooked_beef": 2}) is None
    # digging down: only "did not move down at all" is a verdict; how far is the critic's call
    assert fail(chk("Dig down from y=98 to y=15", {}, {}, 98, 98))
    assert fail(chk("Dig down from y=98 to y=15", {}, {}, 98, 98.6))
    assert chk("Dig down from y=98 to y=15", {}, {}, 98, 96) is None
    assert fail(chk("Dig down 10 blocks", {}, {}, 85, 85))
    assert chk("Dig down 10 blocks", {}, {}, 85, 76) is None
    assert chk("Dig down to y=20 and climb back up", {}, {}, 70, 70) is None
    assert chk("Dig down 10 blocks to reach the iron level", {}, {}, 70, 70) is None
    # nothing to say: the critic alone decides
    for task in ("Equip 1 iron_pickaxe", "Kill 1 zombie", "Mine 3 blorp", "Mine 0 stone",
                 "Explore the cave", "Smelt 2 blorp"):
        assert chk(task, {}, {}) is None, task
    assert tc.check("Mine 1 stone", None, pos(70), {}) is None
    # cases a reviewer raised: real successes must pass
    assert chk("Mine 1 grass block", {}, {"dirt": 1}) is None
    assert chk("Craft 1 flint and steel", {"flint": 1, "iron_ingot": 1}, {"flint_and_steel": 1}) is None
    assert chk("Obtain 4 bricks", {"clay_ball": 4}, {"brick": 4}) is None
    assert chk("Mine 4 clay", {}, {"clay_ball": 16}) is None
    assert chk("Mine 2 glowstone", {}, {"glowstone_dust": 6}) is None
    assert chk("Mine 1 gravel", {}, {"flint": 1}) is None
    assert chk("Craft 1 stone_pickaxe!", {"cobblestone": 3}, {"stone_pickaxe": 1}) is None
    assert chk("Mine 4 wood", {}, {"crimson_stem": 4}) is None
    assert chk("Mine 10 stone", {}, {"cobbled_deepslate": 10}) is None
    # cannot tell: no verdict
    for task, before, after in (("Smelt 4 logs", {"oak_log": 4}, {"charcoal": 4}),
                                ("Smelt 4 stone", {"stone": 4}, {"smooth_stone": 4}),
                                ("Mine 1 oak_log and craft 4 oak_planks", {}, {"oak_planks": 4}),
                                ("Craft 4 oak wood planks", {"oak_log": 1}, {}),
                                ("Collect 1 bucket of water", {"bucket": 1}, {}),
                                ("Mine 3 oak_leaves", {}, {})):
        assert chk(task, before, after) is None, task
    # second review round
    assert chk("Craft 1 coal block from coal", {"coal": 9}, {"coal_block": 1}) is None
    assert chk("Craft 1 minecart with chest", {"minecart": 1, "chest": 1}, {"chest_minecart": 1}) is None
    assert chk("Mine 4 oak_log to craft planks", {}, {"oak_planks": 16}) is None
    assert chk("Craft 1 lapis lazuli block", {"lapis_lazuli": 9}, {"lapis_block": 1}) is None
    assert chk("Mine 5 iron_ore", {}, {"deepslate_iron_ore": 5}) is None
    assert chk("Collect 3 beef", {}, {"cooked_beef": 3}) is None
    assert chk("Craft 4 wall torch", {"coal": 1, "stick": 1}, {"torch": 4}) is None
    assert tc.check(None, {"position": pos(70), "inventory": {}}, pos(70), {}) is None
    # only increases count: using up oak logs while mining birch is still a gain
    assert chk("Mine 2 wood log", {"oak_log": 3}, {"birch_log": 2}) is None
    # an attempt that died lost items; the next one mined some: judged against its own start too
    base = {"position": pos(64), "inventory": {"coal": 10}}
    died = {"position": pos(64), "inventory": {}}
    assert tc.check("Mine 4 coal_ore", base, pos(64), {"coal": 4}, attempt_start=died) is None
    assert fail(tc.check("Mine 4 coal_ore", base, pos(64), {}, attempt_start=died))
    assert tc.check("Dig down 10 blocks", {"position": pos(64), "inventory": {}}, pos(70), {},
                    attempt_start={"position": pos(80), "inventory": {}}) is None
    assert fail(tc.check("Dig down 10 blocks", {"position": pos(64), "inventory": {}}, pos(70), {},
                         attempt_start={"position": pos(70), "inventory": {}}))
    assert tc.check("Dig down 10 blocks", {"position": pos(64), "inventory": {}}, {}, {}) is None  # no y


def action_rule_tests():
    from voyager.agents.action import ActionAgent

    class _LLM:
        model_name = "fake"

    a = ActionAgent.__new__(ActionAgent)
    a.llm = _LLM()
    a.action_rules = False
    off = a.render_system_message().content
    assert "12) The task is judged" not in off
    a.action_rules = True
    on = a.render_system_message().content
    assert "11) Name your function" in on and "12) The task is judged by what happens" in on
    assert on.index("11) Name") < on.index("12) The task") < on.index("13) Before acting, save") \
        < on.index("14) Report in") < on.index("RESPONSE FORMAT")


def critic_rule_tests():
    from voyager.agents.critic import CriticAgent

    c = CriticAgent.__new__(CriticAgent)
    c.delta_rules = False
    off = c.render_system_message().content
    assert "Changes since the task started:" not in off
    c.delta_rules = True
    on = c.render_system_message().content
    assert on.index("Context: The context of the task.") < on.index("Changes since the task started:") \
        < on.index("You should only respond in JSON") < on.index("Here are some examples")
    assert "never count, however many there are" in on
    assert "you only need to check inventory" not in on and "You have 2 oak logs" not in on
    assert "You gained 5 raw_iron during the task." in on and "Items gained is none, so nothing was mined" in on
    assert on.count("Changes since the task started (measured by the game") == 4, on
    assert on.count("INPUT:") == off.count("INPUT:") + 1
    # the edited examples still parse the way the critic must answer
    import json, re
    for block in re.findall(r"RESPONSE:?\n(\{.*?\n\})", on, re.DOTALL):
        json.loads(block)


def curriculum_tests():
    from voyager.agents.curriculum import CurriculumAgent

    def agent(goal_mode, qa_goal, curriculum_rules):
        c = CurriculumAgent.__new__(CurriculumAgent)
        c.goal_mode, c.qa_goal, c.curriculum_rules = goal_mode, qa_goal and goal_mode, curriculum_rules and goal_mode
        c.goal_text = 'Goal: unlock the advancement "Diamonds!": mine diamond_ore.\n'
        c.completed_tasks, c.failed_tasks = ["Mine 1 wood log"], ["Dig down from y=98 to y=15"]
        c.warm_up = {"optional_inventory_items": 0}
        return c

    events = [("observe", {
        "status": {"biome": "forest", "timeOfDay": "day", "entities": {}, "health": 20, "food": 20,
                   "position": pos(98), "equipment": [], "inventoryUsed": 1},
        "voxels": ["dirt", "oak_log"], "blockRecords": ["dirt"], "inventory": {"iron_pickaxe": 1},
    })]
    up = agent(True, False, False)
    assert "Failed tasks that are too hard: Dig down" in up.render_observation(
        events=events, chest_observation="")["failed_tasks"]
    assert "Failed tasks that are too hard: ..." in up.render_system_message().content
    assert "discover as many things" in up.render_system_message_qa_step1_ask_questions().content
    assert "Goal:" not in up.render_human_message_qa_step1_ask_questions(
        events=events, chest_observation="").content

    on = agent(True, True, True)
    obs = on.render_observation(events=events, chest_observation="")["failed_tasks"]
    assert "too hard" not in obs and "instead of avoiding it): Dig down from y=98 to y=15" in obs, obs
    plan = on.render_system_message().content
    assert "Failed tasks that are too hard" not in plan
    assert plan.index("8) Tasks that require") < plan.index("9) Propose only a task") \
        < plan.index("10) Once I have the tools") < plan.index("11) A task whose result") \
        < plan.index("RESPONSE FORMAT")
    assert "9) Propose only" not in up.render_system_message().content
    sys_qa = on.render_system_message_qa_step1_ask_questions().content
    assert "discover as many things" not in sys_qa and "your questions should help me reach it" in sys_qa
    assert sys_qa.index("4) Do not ask questions") < sys_qa.index("5) Every question should help") \
        < sys_qa.index("RESPONSE FORMAT")
    assert "5) Every question should help" not in up.render_system_message_qa_step1_ask_questions().content
    human = on.render_human_message_qa_step1_ask_questions(events=events, chest_observation="").content
    assert human.endswith(on.goal_text), human[-200:]

    # outside goal mode the flags do nothing (Voyager itself refuses them, see goal_test.py)
    off = agent(False, True, True)
    assert "too hard" in off.render_observation(events=events, chest_observation="")["failed_tasks"]


def qa_no_think_tests():
    from voyager.llm import ChatModel

    os.environ["VOYAGER_LLM_EXTRA_BODY"] = '{"top_p": 0.95, "max_tokens": 8192}'
    try:
        plain = ChatModel("m", agent="x")
        assert plain.extra_body == {"top_p": 0.95, "max_tokens": 8192}, plain.extra_body
        quiet = ChatModel("m", agent="x", extra_overrides={"reasoning_effort": "none"})
        assert quiet.extra_body == {"top_p": 0.95, "max_tokens": 8192, "reasoning_effort": "none"}
        assert plain.extra_body == {"top_p": 0.95, "max_tokens": 8192}  # not shared
    finally:
        os.environ.pop("VOYAGER_LLM_EXTRA_BODY")
    assert ChatModel("m", extra_overrides={"reasoning_effort": "none"}).extra_body == {"reasoning_effort": "none"}
    assert ChatModel("m").extra_body is None


if __name__ == "__main__":
    task_check_tests()
    action_rule_tests()
    critic_rule_tests()
    curriculum_tests()
    qa_no_think_tests()
    print("FIXES TEST PASSED")
