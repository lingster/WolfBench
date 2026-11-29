---
name: wolfbench-local-llm
description: Benchmark a self-hosted LLM (llama.cpp, vLLM, Ollama or any OpenAI-compatible endpoint) on WolfBench / Terminal-Bench 2.0 using Harbor's Terminus-2 agent in local Docker, record full multi-turn traces (reasoning, tool calls, observations), summarize results, and import the run into wolfbench-runs/. Use when asked to benchmark, evaluate or run WolfBench against a local/hosted model, or to repeat the Qwen3.8 local benchmark for another model.
---

# Benchmark a local LLM on WolfBench

WolfBench (this repo) only collects and charts results. Runs are executed by
**Harbor** (fork at `~/workarea/harbor`, branch `openclaw-agent`) with the
**Terminus-2** agent, tasks in **local Docker** containers (no Daytona key needed).

Scripts live next to this file in `scripts/` (run them with `uv run`, they declare
their own deps). `SKILL_DIR=.claude/skills/wolfbench-local-llm` below.

## 1. Find the model server

- Ask the user, or discover it: `ps aux | grep -E 'llama-server|vllm'`,
  `ss -ltnp`, `nvidia-smi`.
- Confirm it answers: `curl -s <api_base>/models`.
- Note from the server's flags: **context size** (`-c`), **parallel slots**
  (`-np` for llama.cpp), and that **tool/chat templates are on** (`--jinja` for
  llama.cpp). With `--reasoning-format deepseek` the model's thinking is captured
  separately in the trace as `reasoning_content`.

## 2. Make sure Harbor is installed (one-off)

```sh
[ -d ~/workarea/harbor ] || (cd ~/workarea && \
  git clone https://github.com/WolframRavenwolf/harbor -b openclaw-agent && \
  cd harbor && uv sync && \
  sed -i~ "/suppress_debug_info/s/False/True/" .venv/lib/python3.*/site-packages/litellm/__init__.py)
mkdir -p ~/workarea/harbor/.docker-anon && echo '{}' > ~/workarea/harbor/.docker-anon/config.json
```

**Why `.docker-anon`:** the user's `~/.docker/config.json` has a stale ghcr.io
login, so pulling `ghcr.io/laude-institute/terminal-bench/*` fails with
`denied`. The images are public; an empty `DOCKER_CONFIG` pulls them
anonymously. Never edit the user's own Docker login.

## 3. Generate the config

```sh
uv run $SKILL_DIR/scripts/make_config.py \
  --api-base http://<host>:<port>/v1 \
  --name t2-<model>-<quant>-local
```

It probes the model id, context and slots and writes
`~/workarea/harbor/configs/<name>.yaml`. Override with `--model`, `--n-ctx`,
`--slots`, `--timeout-sec` (default 3600), `--temperature` (0.7),
`--max-output` (8192). Naming convention: `t2-` prefix = Terminus-2.

Extra request fields (thinking mode etc.) go in `--extra-body` as JSON, e.g.
`--extra-body '{"chat_template_kwargs": {"reasoning_effort": "none"}}'`. It is
written to `llm_kwargs.extra_body`, which is where the WolfBench collector reads
the thinking setting from. Check the model's `chat_template.jinja` for which
keys/values it actually honours (e.g. Inkling-2-Mini maps `"none"` to effort
0.0, which still reasons a little).

Concurrency must not exceed the server's parallel slots, otherwise requests
queue and tasks time out unfairly.

## 4. Run (always smoke-test first)

Common env for every Harbor command:

```sh
cd ~/workarea/harbor
export OPENAI_API_KEY=sk-local DOCKER_CONFIG=$PWD/.docker-anon
```

1. **Smoke test** (1 task, 10% timeout; a timeout here is expected, it only
   proves the pipeline works):
   `uv run harbor run -c configs/<name>.yaml -d terminal-bench-sample@2.0 --jobs-dir jobs/<name>-smoke -l 1 --timeout-multiplier 0.1 --agent-setup-timeout-multiplier 1.0`
   Then check `jobs/<name>-smoke/*/*/agent/trajectory.json` has agent steps
   with `tool_calls`. If the trial shows a `RuntimeError`, read
   `*/exception.txt` (usually Docker/image problems, not the model).
2. **Sample run** (10 tasks, real timeouts), in the background (Bash `run_in_background`):
   `uv run harbor run -c configs/<name>.yaml -d terminal-bench-sample@2.0 --jobs-dir jobs/<name>-sample > jobs/<name>-sample.log 2>&1`
3. **Full run** (89 tasks): `uv run harbor run -c configs/<name>.yaml`
   Ask the user before starting: with 1 slot a 27B Q4 model on one RTX 3090
   took ~8 min/task (≈12–13 h for 89). Leaderboard needs full runs; WolfBench
   recommends several replicates.

## 5. Summarize

```sh
uv run $SKILL_DIR/scripts/summarize_run.py ~/workarea/harbor/jobs/<name>-sample
```

Per-task reward, minutes, agent turns, tokens, exception. A `0.0` with no
exception means the agent declared itself done but the verifier failed.

## 6. Traces (already recorded per task)

- `<task>/agent/trajectory.json`: ATIF v1.6, one step per turn with
  `message`, `reasoning_content`, `tool_calls`, `observation`, token `metrics`.
- `<task>/agent/episode-N/`: raw prompt/response per turn.
- `<task>/agent/recording.cast`: asciinema terminal recording.
- Browse: `uv run harbor view jobs/<name>-sample`; export: `harbor traces export`.

## 7. Import into WolfBench

```sh
cp -a ~/workarea/harbor/jobs/<name>-sample /home/ling/workarea/WolfBench/wolfbench-runs/
```

Verify: `uv run python -c "import wolfbench_collect as c; print([ (r['run_dir'], r['score'], c.classify_run(r)) for r in c.collect_local('wolfbench-runs') if '<name>' in r['run_dir']])"`

Runs with <89 tasks are classified as excluded ("sample run" / "test run") and
won't appear on the chart; only full runs do. Don't commit unless asked; if
committing, the existing runs only track `config.json`, `result.json`, `job.log`.
Upload to Weave / chart via the dashboard (`uvx marimo run --sandbox wolfbench-dashboard.py`).

## Reference result

Qwen3.8-27B UD-Q4_K_S, llama.cpp, 64k ctx, 1 slot, sample run (2026-10-27):
5/10 passed in 1h23m (`wolfbench-runs/t2-qwen3.8-27b-q4ks-local-sample`).
