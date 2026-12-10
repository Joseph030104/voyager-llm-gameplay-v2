# Experiment design

The question: with the experience of the 2025 capstone, does a fixed goal plus
a few rules help small local models survive in the world, and can they be
scored more fairly? Each change is a separate switch that is off by default,
so a run can turn on exactly one thing and be compared with a run that did not.

## Variables

**Independent (one per comparison):**

| Switch | Values | What it changes |
|---|---|---|
| `VOYAGER_MODEL` | e.g. `qwen3.5:9b-q8_0`, `llama3.1:8b-instruct-q8_0` | the model behind every agent |
| `VOYAGER_GOAL` | 0 / 1 | open-ended curriculum, or work through `voyager/goals.py` GOALS in order |
| `VOYAGER_LESSONS` | 0 / 1 | lesson memory (`voyager/agents/lessons.py`) |
| `VOYAGER_CRITIC_DELTA` | 0 / 1 | critic also sees height and item changes since the task started |
| `VOYAGER_GOAL_SKIP_ITERS` | 0 / N | set a goal aside after N iterations without unlocking it (goal mode) |

**Controlled (the same in every run unless the comparison is about it):**

| Variable | Value | Where |
|---|---|---|
| World seed | `MC_SEED=-2171441100564293352` | `.env`, recorded as `mc_seed` |
| Fresh world | a new `MC_LEVEL` per run | `.env`; `tools/start_run.sh` refuses an existing one |
| Iterations | 160 for full runs; 80 for the condition series below | `VOYAGER_MAX_ITERATIONS` |
| Retries per task | 4 | Voyager default |
| Minecraft | 1.19 Fabric, peaceful, then easy after 15 tasks (Voyager) | `docker-compose.yml` |
| Context | 16384 tokens | `OLLAMA_CONTEXT_LENGTH` |
| Sampling | per model, from its model card; the same for every run of that model | `VOYAGER_TEMPERATURE`, `VOYAGER_LLM_EXTRA_BODY` |
| Same model for all agents | yes (action, curriculum, critic, skill, QA, lessons) | `run_voyager.py` |
| Code version | one commit per comparison | recorded as `git_commit`; `tools/start_run.sh` refuses uncommitted changes |
| Hardware | RTX 5070 12 GB, model 100% on GPU | check `ollama ps` |

Every run writes all of the above to `runs/<name>/run_meta.jsonl`.

**Dependent (results):**

- Advancements unlocked, read from the game's own file (`result.json`
  `advancements`, `tech_tree_unlocked`), never from the critic.
- The iteration at which each was first seen (`advancement_iterations`).
- Goals set aside (`goal_skips`), completed and failed tasks, skills, items per iteration.
- LLM calls and time per agent (`llm_calls.jsonl`).

## Known limitations

- With temperature above 0 two runs of the same condition differ. One run
  per condition is a case study; repeat each condition (trials) before
  claiming a difference.
- When a task crashes, Voyager resets the bot and gives its items back, which
  restores tool durability. The same in every condition, but durability is
  not a real constraint here.
- The critic is the model under test, so its mistakes (false positives from
  chat, tasks it cannot judge) differ between models. Advancement scoring is
  independent of it; `VOYAGER_CRITIC_DELTA` reduces those mistakes.
- The model sees text only (nearby blocks within 8 blocks horizontally and
  2 vertically, inventory, position), not the screen.

## Runs

`RUN_NAME` is `<model>/<condition>-seed<trial>`; the world seed is the same in
every trial, so "seed" counts repeats.

| Condition | GOAL | LESSONS | CRITIC_DELTA | GOAL_SKIP_ITERS |
|---|---|---|---|---|
| `open` | 0 | 0 | 0 | 0 |
| `goal` | 1 | 0 | 0 | 0 |
| `goal-lessons` | 1 | 1 | 0 | 0 |
| `goal-rules` | 1 | 0 | 1 | 30 |
| `goal-all` | 1 | 1 | 1 | 30 |

The first condition series (qwen3.5, `-i80` in the run name) uses 80
iterations and `GOAL_SKIP_ITERS=20` to fit a day. The 160-iteration `goal`
run is its baseline, read at iteration 80 from its `advancement_iterations`
(advancements are only ever added, so the score at any iteration is known).
Caveat: 20 is below the 23 iterations qwen3.5 needed for diamonds, so skipping
can set aside a goal it would have reached.

Comparisons: `goal` vs `open` (fixed goal), `goal-lessons` vs `goal` (memory),
`goal-rules` vs `goal` (rules), `goal-all` vs the rest (together), and the same
conditions across models.

Start a run with `tools/start_run.sh` after editing `.env`.
