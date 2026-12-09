"""Offline smoke test of the whole Voyager loop without Minecraft or a GPU.

- A fake OpenAI-compatible server answers chat + embedding requests with
  canned, well-formed replies for each agent (curriculum, QA, action, critic,
  skill description).
- VoyagerEnv is replaced by a fake environment that returns observations in the
  same shape the mineflayer bot produces and "gives" the bot an oak log when the
  generated program calls mineBlock.

It checks that: the new voyager/llm.py layer works over real HTTP, chromadb
skill / QA stores persist, a skill is learned and saved, checkpoints resume,
and run_voyager.py writes result.json. Run with:  python tests/smoke_test.py
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------------------
# Fake OpenAI-compatible server
# ---------------------------------------------------------------------------

ACTION_REPLY = """Explain: none.
Plan:
1) Mine one oak log.
Code:
```javascript
async function mineOneOakLog(bot) {
  await mineBlock(bot, "oak_log", 1);
  bot.chat("Mined 1 oak log.");
}
```"""

CALLS: list[dict] = []


def chat_reply(messages: list[dict]) -> str:
    system = messages[0]["content"]
    if "You are a helpful assistant that tells me the next immediate task" in system:
        return "Reasoning: I have no wood yet.\nTask: Mine 1 wood log."
    if "You are a helpful assistant that asks questions" in system:
        return (
            "Reasoning: I need wood.\n"
            "Question 1: What are the blocks that I can find in the forest in Minecraft?\n"
            "Concept 1: forest\n"
        )
    if "You are a helpful assistant that answer my question about Minecraft" in system:
        return "Answer: Oak logs can be mined by hand."
    if "You are a helpful assistant that writes Mineflayer javascript code" in system:
        return ACTION_REPLY
    if "You are an assistant that assesses my progress" in system:
        inv = messages[1]["content"]
        ok = "oak_log" in inv
        return json.dumps({"reasoning": "checked inventory", "success": ok, "critique": "" if ok else "Mine a log."})
    if "You are a helpful assistant that writes a description" in system:
        return "The function mines one oak log."
    raise AssertionError("unexpected system prompt: " + system[:120])


def fake_embedding(text: str, dim: int = 32) -> list[float]:
    h = hashlib.sha256(text.encode()).digest()
    return [b / 255.0 for b in (h * 2)[:dim]]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # quiet
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        CALLS.append({"path": self.path, "model": body.get("model")})
        if self.path.endswith("/chat/completions"):
            content = chat_reply(body["messages"])
            out = {
                "id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
            }
        elif self.path.endswith("/embeddings"):
            inputs = body["input"] if isinstance(body["input"], list) else [body["input"]]
            out = {"object": "list", "model": body["model"],
                   "data": [{"object": "embedding", "index": i, "embedding": fake_embedding(t)}
                            for i, t in enumerate(inputs)],
                   "usage": {"prompt_tokens": 1, "total_tokens": 1}}
        else:
            self.send_response(404); self.end_headers(); return
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


# ---------------------------------------------------------------------------
# Fake Minecraft environment
# ---------------------------------------------------------------------------

def observation(inventory: dict, tick: int) -> dict:
    return {
        "voxels": ["grass_block", "dirt", "oak_log", "oak_leaves"],
        "blockRecords": ["grass_block", "dirt", "oak_log"],
        "inventory": dict(inventory),
        "nearbyChests": {},
        "status": {
            "health": 20, "food": 20, "saturation": 5, "oxygen": 20,
            "position": {"x": 0.5, "y": 64, "z": 0.5}, "velocity": {"x": 0, "y": 0, "z": 0},
            "yaw": 0, "pitch": 0, "onGround": True, "equipment": [None] * 6, "name": "bot",
            "biome": "forest", "entities": {}, "timeOfDay": "day",
            "inventoryUsed": len(inventory), "elapsedTime": tick,
        },
    }


class FakeEnv:
    def __init__(self, **kwargs):
        self.inventory: dict = {}
        self.tick = 0
        self.steps = 0

    def reset(self, *, seed=None, options=None):
        options = options or {}
        if options.get("mode", "hard") == "hard":
            self.inventory = dict(options.get("inventory", {}))
        return [("observe", observation(self.inventory, self.tick))]

    def step(self, code, programs=""):
        self.steps += 1
        self.tick += 20
        events = []
        if 'mineBlock(bot, "oak_log"' in code or "mineOneOakLog(bot)" in code:
            self.inventory["oak_log"] = self.inventory.get("oak_log", 0) + 1
            events.append(("onChat", {**observation(self.inventory, self.tick), "onChat": "Mined 1 oak log."}))
        events.append(("observe", observation(self.inventory, self.tick)))
        return copy.deepcopy(events)

    def close(self):
        return True


# ---------------------------------------------------------------------------


def main() -> int:
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}/v1"

    work = Path(tempfile.mkdtemp(prefix="voyager-smoke-"))
    os.environ.update({
        "VOYAGER_LLM_BASE_URL": base,
        "VOYAGER_EMBED_MODEL": "fake-embed",
        "VOYAGER_LLM_LOG": str(work / "run" / "llm_calls.jsonl"),
    })

    import voyager.voyager as vv
    vv.VoyagerEnv = FakeEnv
    import run_voyager

    run_dir = work / "run"
    argv = ["--model", "fake-chat", "--run-dir", str(run_dir), "--max-iterations", "2"]
    try:
        run_voyager.main(argv)
        result = json.loads((run_dir / "result.json").read_text())
        assert "Mine 1 wood log" in result["completed_tasks"], result
        assert result["skills"] == ["mineOneOakLog"], result
        assert (run_dir / "ckpt" / "skill" / "code" / "mineOneOakLog.js").exists()
        log_lines = (run_dir / "llm_calls.jsonl").read_text().splitlines()
        agents = {json.loads(l)["agent"] for l in log_lines}
        assert {"curriculum", "action", "critic", "skill", "curriculum_qa"} <= agents, agents
        assert any(c["path"].endswith("/embeddings") for c in CALLS)
        first_pass_iters = result["iterations"]

        # Resume: the checkpoint must load (vector stores in sync with json files).
        run_voyager.main(argv[:-1] + ["4"])
        meta = [json.loads(l) for l in (run_dir / "run_meta.jsonl").read_text().splitlines()]
        assert meta[0]["resume"] is False and meta[1]["resume"] is True, meta
        result2 = json.loads((run_dir / "result.json").read_text())
        assert result2["iterations"] > first_pass_iters, (result2["iterations"], first_pass_iters)
        print(f"SMOKE TEST PASSED: {len(log_lines)} LLM calls logged, "
              f"{result2['iterations']} iterations, skills={result2['skills']}")
        return 0
    finally:
        server.shutdown()
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
