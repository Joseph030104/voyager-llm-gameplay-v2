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

> **How this was built.** I set the research direction and made the design and
> experiment decisions: fixed goals instead of open exploration, scoring from
> the game's own records rather than the model's self-assessment, no hidden hints
> so that the bot plays like a real player, and the run conditions and
> comparisons. Much of the code was written with an AI coding assistant (Claude
> Code), credited as co-author in the commits. I reviewed the changes, ran the
> experiments and read the logs to find the failure modes that the fixes address.
>
> 研究方向、系統與實驗設計（固定目標、以遊戲紀錄評分、不給隱藏提示以模擬真實玩家、
> 實驗條件與比較方式）由我決定；大部分程式以 AI 程式助理（Claude Code）協助撰寫，
> 並在提交紀錄中標為共同作者。我負責審閱修改、執行實驗，並從紀錄中找出失敗模式。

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

## Goal runs: fixed goals, scored by the game (in progress)

Upstream Voyager explores open-endedly and the critic model decides whether a
task succeeded. With small local models that made runs hard to compare: in one
rebuilt run the critic accepted 46 tasks, of which only 1 had really been done
in the game. The follow-up work fixes
the goal and measures progress from the game itself, so that different models
can be compared under the same conditions:

- **Goal mode**: the curriculum works toward Minecraft advancements in order
  (crafting table → stone → stone pickaxe → smelted iron → iron pickaxe → diamonds).
- **Scoring from the game**: advancements are read from the server's own
  files after every attempt; each is credited to the iteration that unlocked
  it. The iteration budget is a hard cap.
- **Simulate a real player**: no hidden hints (cave positions, ore depths);
  the remaining super-human abilities of the setup are listed as limitations.
- **Optional switches** (all off by default, so upstream behaviour is kept):
  lesson memory from failed tasks, a critic that sees what changed during the
  task, a game-measured check that overrules a false success, and general
  rules for the action, curriculum and critic prompts.

Design, controlled variables and known limitations:
[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

**First results** (Qwen 3.5 9B, temperature 0.6, one world seed, one run per
condition, so a case study rather than a measured difference). Iteration at
which each goal advancement was unlocked:

| Advancement | Goal mode only | + lesson memory | + lesson memory, critic sees changes |
|---|---|---|---|
| Minecraft (crafting table) | 10 | 10 | 5 |
| Stone Age | 18 | 13 | 13 |
| Getting an Upgrade (stone pickaxe) | 28 | 15 | 14 |
| Acquire Hardware (smelt iron) | 44 | 26 | 29 |
| Isn't It Iron Pick | 47 | 36 | 30 |
| Diamonds! | 70 | stopped at 43 | not found |
| Iteration budget | 160 | 80, stopped by hand at 43 | 50 |

All three runs predate the hard cap and the per-attempt scoring: an
advancement could be credited up to 3 iterations late, and the last run's
final task went on to iteration 54 (it still found no diamonds). The first run
used earlier code, before the switches existed; none of the three used the
game-measured check or the general prompt rules. Advancements outside the
goal chain (e.g. armor) are left out. Runs with the general rules, other
models and other seeds are under way.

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
.venv/bin/python tests/lesson_test.py
.venv/bin/python tests/goal_test.py
.venv/bin/python tests/fixes_test.py
```

The smoke test runs the full learn loop (curriculum → QA → action → critic →
skill library → resume) against a fake OpenAI-compatible server and a fake
Minecraft environment. No GPU and no game are needed. The other tests cover
lesson memory, goal mode and scoring, and the optional switches the same way.

## Roadmap

1. ✅ Reproducible environment
2. ✅ Goal mode, scoring from the game's advancements, lesson memory
3. 🔄 General rules for small models; first runs on one seed (Qwen 3.5 9B, Llama 3.1 8B)
4. Benchmark: three models on three new seeds, each from empty memory, scored by the iteration of each advancement within a fixed budget (first to diamonds)
5. Repeated runs per condition, and an updated bilingual report comparing 2025 and 2026 results
