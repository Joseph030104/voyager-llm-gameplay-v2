"""Offline test of lesson memory (VOYAGER_LESSONS=1), reusing the smoke test's fakes.

Scenario: the first attempt at "Mine 1 wood log" gets the execution error
"No crafting table nearby" and fails, the second attempt succeeds. Lesson
memory must then:
- ask the model for lessons and keep the one whose evidence is a real error,
- reject the one whose evidence never appeared in the feedback,
- show the kept lesson to the action agent in the next task and score it,
- log everything under ckpt/lesson/.
It also checks the reply parser and that lesson memory stays off by default.
Run with:  python tests/lesson_test.py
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

GOOD = "When craftItem says there is no crafting table nearby, place a crafting_table with placeItem before crafting."
LESSON_REPLY = (
    f"<think>the error says no table</think>\nLesson 1: {GOOD}\n"
    "Evidence 1: `No crafting table nearby`\n"
    "Lesson 2: When mining at night, carry a torch.\n"
    "Evidence 2: It is too dark to see\n"
)
ACTION_HUMAN_MESSAGES: list[str] = []
_orig_chat_reply = S.chat_reply


def chat_reply(messages):
    system = messages[0]["content"]
    if "turns a Minecraft bot's mistakes into short, reusable lessons" in system:
        return LESSON_REPLY
    if "writes Mineflayer javascript code" in system:
        ACTION_HUMAN_MESSAGES.append(messages[1]["content"])
    return _orig_chat_reply(messages)


S.chat_reply = chat_reply  # Handler looks it up as a module global


class FailFirstEnv(S.FakeEnv):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.program_runs = 0

    def step(self, code, programs=""):
        if "mineOneOakLog(bot)" in code:
            self.program_runs += 1
            if self.program_runs == 1:
                self.steps += 1
                self.tick += 20
                obs = S.observation(self.inventory, self.tick)
                return [("onError", {**obs, "onError": "No crafting table nearby"}), ("observe", obs)]
        return super().step(code, programs)


def test_parser():
    from voyager.agents.lessons import LessonMemory

    parse = LessonMemory.parse
    assert parse(None, "NONE") == []
    assert parse(None, "<think>hmm</think>\nNONE") == []
    got = parse(None, LESSON_REPLY)
    assert [g["lesson"] for g in got] == [GOOD, "When mining at night, carry a torch."], got
    assert got[0]["evidence"] == "No crafting table nearby", got
    # A reply that merely starts with "None..." still yields its lessons.
    got = parse(None, f"None of the existing lessons apply.\nLesson 1: {GOOD}\nEvidence 1: No crafting table nearby")
    assert [g["lesson"] for g in got] == [GOOD], got
    # A lesson without evidence must not swallow the next lesson.
    got = parse(None, f"Lesson 1: dangling\nLesson 2: {GOOD}\nEvidence 2: No crafting table nearby")
    assert got == [{"lesson": GOOD, "evidence": "No crafting table nearby"}], got
    # Evidence on the next line inside a code fence; **bold** labels.
    got = parse(None, f"**Lesson 1:** {GOOD}\n**Evidence 1:**\n```\nNo crafting table nearby\n```")
    assert got == [{"lesson": GOOD, "evidence": "No crafting table nearby"}], got
    # Unclosed <think> (cut off while reasoning) yields nothing.
    assert parse(None, f"<think>Lesson 1: {GOOD}\nEvidence 1: No crafting table nearby") == []
    # An empty lesson is dropped by the parser.
    assert parse(None, "Lesson 1:   \nEvidence 1: No crafting table nearby") == []


def test_checker():
    """The two wrong lessons of the qwen3.5 run, and correct ones that must pass, against the real data."""
    from voyager.agents.lesson_check import LessonChecker

    c = LessonChecker()
    assert not c.missing, f"game data not found: {c.missing}"
    assert {"stick", "oak_planks", "iron_ingot"} <= c.items and {"dig", "equip", "activateItem"} <= c.bot_members
    strip = LessonChecker.strip_explanation
    l001 = ('When mining blocks, use mineBlock(bot, "oak_log") instead of bot.dig() '
            "since bot.dig doesn't exist in Mineflayer.")
    assert strip(l001) == 'When mining blocks, use mineBlock(bot, "oak_log") instead of bot.dig().', strip(l001)
    assert c.check(strip(l001)) is None
    assert c.check(l001).startswith("claims an existing Mineflayer API is missing"), c.check(l001)
    assert strip("When crafting, place a crafting_table first.") == "When crafting, place a crafting_table first."
    l006 = ("When crafting a wooden pickaxe, craft 2 sticks first using 6 oak_planks "
            "before attempting to craft the pickaxe itself.")
    assert c.check(l006) == "recipe: 2 stick take 2 oak_planks, not 6", c.check(l006)
    assert c.check("When you need sticks, use 6 oak_planks to craft 2 sticks.") is not None
    for ok in ["When crafting 1 iron_pickaxe, have 3 iron_ingot and 2 sticks.",
               "When crafting 4 sticks, use 2 oak planks.",
               "When making 4 oak_planks, mine 1 oak_log first.",
               "When filling a bucket with lava, equip the bucket, call bot.lookAt on the lava, then bot.activateItem().",
               "When pathing to a block, use bot.pathfinder.goto with GoalNear."]:
        assert c.check(ok) is None, (ok, c.check(ok))
    assert c.check("When digging, call bot.digBlockFast(block).").startswith("unknown Mineflayer API")
    # cases from the independent review: correct lessons that must not be rejected ...
    for ok in ["Craft 1 wooden_pickaxe using 3 oak_planks and 2 sticks.",
               "When a recipe needs sticks, craft 1 wooden_pickaxe with 3 oak_planks and 2 sticks.",
               "Skip bot.dig if the block does not exist.",
               "Use bot.pathfinder.goto if a crafting_table is not available.",
               "In 1.19 oak_planks come from any log; craft 4 oak_planks from 1 oak_log.",
               "If you have 0 sticks, craft 4 sticks using 2 oak_planks.",
               "Mine 2 oak_logs to get 8 oak_planks, then craft 4 sticks using 2 oak_planks.",
               "Craft 1 oak fence gate using 2 oak planks and 4 sticks."]:
        assert c.check(ok) is None, (ok, c.check(ok))
    # ... and false ones that must be
    assert c.check("Never use bot.dig because it does not exist.").startswith("claims an existing")
    assert c.check("Bot.dig is undefined, so use mineBlock.").startswith("claims an existing")
    assert c.check("Use 3 oak_planks to craft 4 sticks.").startswith("recipe: 4 stick take 2")
    # an explanation that is the whole sentence is not cut
    assert strip(" Because lava is dangerous, avoid digging down.") == " Because lava is dangerous, avoid digging down."
    # without the data the checks are skipped, never fatal
    empty = LessonChecker(node_modules="/nonexistent")
    assert empty.missing and empty.check(l006) is None


def run(lessons_on: bool, work: Path, base: str):
    import voyager.voyager as vv
    import run_voyager

    vv.VoyagerEnv = FailFirstEnv
    run_dir = work / ("on" if lessons_on else "off")
    os.environ["VOYAGER_LLM_LOG"] = str(run_dir / "llm_calls.jsonl")
    argv = ["--model", "fake-chat", "--run-dir", str(run_dir), "--max-iterations", "3"]
    if lessons_on:
        argv.append("--lessons")
    run_voyager.main(argv)
    return run_dir


def main() -> int:
    test_parser()
    test_checker()
    server = ThreadingHTTPServer(("127.0.0.1", 0), S.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}/v1"
    os.environ.update({"VOYAGER_LLM_BASE_URL": base, "VOYAGER_EMBED_MODEL": "fake-embed"})
    os.environ.pop("VOYAGER_LESSONS", None)
    work = Path(tempfile.mkdtemp(prefix="voyager-lessons-"))
    try:
        # Off by default: no lesson calls, no lesson dir, prompts unchanged.
        ACTION_HUMAN_MESSAGES.clear()
        off = run(False, work, base)
        assert not (off / "ckpt" / "lesson").exists()
        agents = {json.loads(l)["agent"] for l in (off / "llm_calls.jsonl").read_text().splitlines()}
        assert "lesson" not in agents, agents
        assert not any("Lessons from your earlier mistakes" in m for m in ACTION_HUMAN_MESSAGES)

        # On.
        ACTION_HUMAN_MESSAGES.clear()
        on = run(True, work, base)
        meta = json.loads((on / "run_meta.jsonl").read_text().splitlines()[0])
        assert meta["lessons"] is True and meta["models"]["lesson"] == "fake-chat", meta
        lessons = json.loads((on / "ckpt" / "lesson" / "lessons.json").read_text())
        assert [v["text"] for v in lessons.values()] == [GOOD], lessons
        (lid, lesson), = lessons.items()
        assert lesson["evidence"] == "No crafting table nearby", lesson
        events = [json.loads(l) for l in (on / "ckpt" / "lesson" / "events.jsonl").read_text().splitlines()]
        reflects = [e for e in events if e["type"] == "reflect"]
        assert reflects and reflects[0]["rejected"][0]["reason"] == "evidence not found in feedback", reflects
        # The lesson is shown in a later task and scored.
        shown = [m for m in ACTION_HUMAN_MESSAGES if GOOD in m]
        assert shown, "lesson never shown to the action agent"
        assert shown[0].index("Lessons from your earlier mistakes") < shown[0].index("Task: ")
        assert lesson["shown"] >= 1, lesson
        assert any(e["type"] == "outcome" and lid in e["shown"] for e in events), events
        agents = {json.loads(l)["agent"] for l in (on / "llm_calls.jsonl").read_text().splitlines()}
        assert "lesson" in agents, agents

        # Resume keeps the lessons and the index in sync.
        run_voyager_argv = ["--model", "fake-chat", "--run-dir", str(on), "--max-iterations", "4", "--lessons"]
        os.environ["VOYAGER_LLM_LOG"] = str(on / "llm_calls.jsonl")
        import run_voyager

        run_voyager.main(run_voyager_argv)
        lessons2 = json.loads((on / "ckpt" / "lesson" / "lessons.json").read_text())
        assert lid in lessons2 and lessons2[lid]["shown"] >= lesson["shown"], lessons2
        print(f"LESSON TEST PASSED: kept {list(lessons2)}, shown {lessons2[lid]['shown']}x")
        return 0
    finally:
        server.shutdown()
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
