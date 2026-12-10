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
_orig_chat_reply = S.chat_reply


def chat_reply(messages):
    if "tells me the next immediate task" in messages[0]["content"]:
        CURRICULUM_MESSAGES.append((messages[0]["content"], messages[1]["content"]))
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


def run(work: Path, name: str, extra: list[str]):
    import voyager.voyager as vv
    import run_voyager

    vv.VoyagerEnv = ServerEnv
    run_dir = work / name
    os.environ["VOYAGER_LLM_LOG"] = str(run_dir / "llm_calls.jsonl")
    run_voyager.main(["--model", "fake-chat", "--run-dir", str(run_dir), "--max-iterations", "3"] + extra)
    return run_dir


def main() -> int:
    unit_tests()
    server = ThreadingHTTPServer(("127.0.0.1", 0), S.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    os.environ.update({"VOYAGER_LLM_BASE_URL": f"http://127.0.0.1:{server.server_address[1]}/v1",
                       "VOYAGER_EMBED_MODEL": "fake-embed"})
    for k in ("VOYAGER_GOAL", "VOYAGER_MC_WORLD_DIR", "VOYAGER_LESSONS"):
        os.environ.pop(k, None)
    work = Path(tempfile.mkdtemp(prefix="voyager-goal-"))
    try:
        # Without --goal and without a world dir: upstream behaviour, no /save-all, no goal text.
        CURRICULUM_MESSAGES.clear(); SAVES.clear()
        off = run(work, "off", [])
        assert not SAVES, SAVES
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
        assert set(iters) == {"minecraft:story/root"} and iters["minecraft:story/root"] >= 1, iters
        print(f"GOAL TEST PASSED: {len(SAVES)} saves, unlocked at iteration {iters['minecraft:story/root']}")
        return 0
    finally:
        server.shutdown()
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(WORLD, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
