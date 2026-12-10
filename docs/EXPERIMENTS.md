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
| `VOYAGER_CRITIC_CHECK` | 0 / 1 | a game-measured check overrules the critic's success when the task added nothing (`voyager/agents/task_check.py`); with `CRITIC_DELTA` also critic rules to judge by the changes |
| `VOYAGER_ACTION_RULES` | 0 / 1 | action rules 12-14: only what the task does counts, check then act, report only what happened |
| `VOYAGER_QA_GOAL` | 0 / 1 | the curriculum's question step sees the goal and asks what it needs (goal mode) |
| `VOYAGER_QA_NO_THINK` | 0 / 1 | `reasoning_effort=none` for the curriculum questions and answers (time only) |
| `VOYAGER_CURRICULUM_RULES` | 0 / 1 | planning rules 9-11, failed tasks shown as "try another way" instead of "too hard" (goal mode) |

The rule texts are in the agents (`_ACTION_RULES`, `_PLAN_RULES`, `_QA_RULES`,
`_DELTA_RULES`) and are added to upstream's prompts only when the switch is on.
`ACTION_RULES`, `CURRICULUM_RULES` and the critic rules all say a task is judged by
what changes while it runs, so they belong with `CRITIC_DELTA=1` and `CRITIC_CHECK=1`.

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
- The iteration at which each was first seen (`advancement_iterations`). An
  iteration is one code attempt. The advancements are read after every
  attempt, and `VOYAGER_MAX_ITERATIONS` is a hard cap: a task still running at
  the limit stops there. Upstream read them only before the next task and
  checked the limit only between tasks, so in runs before this change
  (`git_commit` up to 80d7985) an advancement can be credited up to 3
  iterations late, and the last task could run up to 4 attempts past the
  limit (goal-all-i50 reached 54). Compare those runs only within the limit.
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
  2 vertically, inventory, position), not the screen. That list includes
  blocks behind walls, and `bot.findBlock` searches loaded chunks: abilities a
  real player does not have, the same in every condition.
- `VOYAGER_CRITIC_CHECK` compares inventory counts, so a task that gathered an
  item and used up as many of it in the same attempt (placing cobblestone while
  mining stone) looks like no gain and is failed. It only judges tasks it can
  read; everything else stays with the critic.
- The upstream action prompt forbids `bot.dig`, and no primitive digs down, so
  "dig down" tasks need the model to combine pathfinding and mining itself.

The goal-run fixes (the five switches after `GOAL_SKIP_ITERS`) came from
watching the qwen3.5 runs: the curriculum's question step asked open-ended
questions unrelated to the goal and spent minutes thinking about each answer;
failed tasks were listed as "too hard", so the curriculum stopped proposing the
dig-down the diamond goal needs; the critic passed "Mine 10 cobblestone" on 90
cobblestone already held; and the action code often checked the inventory and
returned without acting.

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
