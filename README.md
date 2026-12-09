# Voyager × Open-Source LLMs, rebuilt (2026)

This repo rebuilds and improves my 2025 Tamkang University capstone,
[The Application of LLM and Gameplay](https://github.com/Joseph030104/voyager-llm-gameplay):
running the [Voyager](https://github.com/MineDojo/Voyager) Minecraft agent with
locally hosted open-source models instead of GPT-4. The original code was lost.
This version is a reproducible, one-command environment that the follow-up
experiments run on.

這個 repo 用 2026 年的工具重建並改進我在淡江大學的專題「The Application of LLM and Gameplay」：讓 Voyager 改用本地開源模型，取代 GPT-4，在 Minecraft 裡自主學習。

> Upstream Voyager is MIT-licensed © MineDojo. The first commit in this repo is an
> unmodified copy of upstream `55e45a8`, so every change below is visible as a diff.

## What changed vs. upstream Voyager and the 2025 capstone

| Area | Upstream / 2025 capstone | This rebuild |
|---|---|---|
| LLM client | `langchain` 0.0.x `ChatOpenAI` (import paths no longer exist) | `voyager/llm.py`, built directly on the `openai` v1 SDK. It works with any OpenAI-compatible server (Ollama, vLLM, llama.cpp, LocalAI). |
| Model server | LocalAI in Docker, CPU, 1200 s timeouts | Ollama on the GPU (RTX 5070, 12 GB), with an explicit 16k context window |
| Vector store | langchain `Chroma` + OpenAI embeddings | `chromadb` 1.x + local embeddings (`nomic-embed-text`), normalised vectors |
| Minecraft | Client + LAN world + 5 Fabric mods, 2 from CurseForge and 1 compiled by hand | Dedicated Fabric 1.19 server in Docker (`itzg/minecraft-server`) with only Fabric API + Carpet |
| Server pause | *Multiplayer Server Pause* mod (`/pause`) | Carpet `/tick freeze` (also a toggle) |
| Respawn | *Better Respawn* mod | `/spawnpoint` after every step |
| Python / Node | 3.9.20 / 18.20.3 via `asdf` | 3.11 / 22 in a container; npm lockfiles committed |
| `mineflayer-collectblock` TS errors | `@ts-ignore` | type-correct fix |
| Run management | edited `max_iterations` in code, manual resume | `run_voyager.py`: CLI or env vars, auto-resume, per-call LLM log (`llm_calls.jsonl`), `result.json` |

### Bugs found while rebuilding (both affect any fresh Voyager install)

1. **Babel 8 breaks every action reply.** Voyager loads `@babel/core` through
   JSPyBridge, which installs the *latest* npm release on first use. Babel 8 made
   `parse()` async-only, so every generated program fails with
   "Error parsing action response". Pinned to Babel 7.
2. **One unparseable reply on the first iteration aborts the task.** When the
   action reply can't be parsed, `EventRecorder.record([])` indexed `events[0]`
   before the start position was known, which raised `IndexError` and threw away
   the task. Weak models hit this often. It may explain part of the "crashes"
   we saw with Phi-3 in 2025.

Also worth knowing: Ollama's default context window is shorter than Voyager's
action prompt (about 6k tokens plus the skills), and the prompt is truncated
without any warning. `docker-compose.yml` sets `OLLAMA_CONTEXT_LENGTH=16384`.

## Quick start

Requirements: Docker with GPU support (on Windows: Docker Desktop + WSL2, see
[docs/SETUP_WINDOWS.md](docs/SETUP_WINDOWS.md)).

```bash
cp .env.example .env                       # choose model, seed, run name
docker compose up -d minecraft ollama      # first start downloads Minecraft + mods (~2 min)
docker compose --profile tools run --rm pull      # download the models named in .env
docker compose --profile tools run --rm voyager   # start learning
```

Results go to `runs/$RUN_NAME/`:

- `ckpt/`: Voyager checkpoint (skills, curriculum, events). Re-running resumes from it.
- `llm_calls.jsonl`: every prompt and response, with latency and token counts.
- `run_meta.jsonl`, `result.json`: config, completed and failed tasks, `item_vs_iter`.

To watch the bot, join `localhost:25565` from a Minecraft **1.19** client
(offline-mode server).

## Tests

```bash
uv venv -p 3.11 .venv && uv pip install -p .venv -r requirements.txt -e .
(cd voyager/env/mineflayer/mineflayer-collectblock && npm ci && npx tsc) && (cd voyager/env/mineflayer && npm ci)
.venv/bin/python tests/smoke_test.py
```

The smoke test runs the full learn loop (curriculum → QA → action → critic →
skill library → resume) against a fake OpenAI-compatible server and a fake
Minecraft environment. No GPU and no game are needed.

## Roadmap

1. ✅ Reproducible environment (this commit set)
2. Structured output + 2026 open models (8B Q8 and 14B Q4 tiers), with Llama-3.1-8B as the control
3. Multi-seed benchmark on the tech-tree milestones (wood → stone → iron → diamond) and iterations-to-milestone
4. Updated bilingual report comparing 2025 and 2026 results
