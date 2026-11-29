# /// script
# requires-python = ">=3.11"
# dependencies = ["loguru", "pyyaml"]
# ///
"""Generate a Harbor (Terminus-2) job config for any OpenAI-compatible LLM server.

Probes the server (llama.cpp, vLLM, Ollama's /v1, ...) for model id, context
size and parallel slots, then writes a WolfBench-style t2-*.yaml config.
Every probed value can be overridden from the command line.
"""
import argparse
import json
import sys
import urllib.request
from pathlib import Path

import yaml
from loguru import logger

HARBOR_DIR = Path.home() / "workarea" / "harbor"


def fetch_json(url: str) -> dict | None:
    """GET a JSON endpoint, returning None on any failure."""
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            return json.loads(resp.read())
    except Exception as exc:  # noqa: BLE001 - probing is best-effort
        logger.debug(f"probe failed for {url}: {exc}")
        return None


def probe_server(api_base: str) -> dict:
    """Return {'model', 'n_ctx', 'slots'} discovered from the server (may be partial)."""
    found: dict = {}
    models = fetch_json(f"{api_base}/models")
    if models and models.get("data"):
        first = models["data"][0]
        found["model"] = first.get("id")
        n_ctx = (first.get("meta") or {}).get("n_ctx")  # llama.cpp
        n_ctx = n_ctx or first.get("max_model_len")  # vLLM
        if n_ctx:
            found["n_ctx"] = int(n_ctx)
    root = api_base.removesuffix("/v1")
    props = fetch_json(f"{root}/props")  # llama.cpp only
    if props:
        found["slots"] = props.get("total_slots")
        found.setdefault("n_ctx", (props.get("default_generation_settings") or {}).get("n_ctx"))
    return {k: v for k, v in found.items() if v}


def build_config(name: str, model: str, api_base: str, n_ctx: int, slots: int,
                 timeout_sec: int, temperature: float, max_output: int,
                 extra_body: dict | None = None) -> dict:
    """Build the Harbor job config dict (local Docker, Terminus-2)."""
    cfg = {
        "jobs_dir": f"jobs/{name}",
        "orchestrator": {
            "type": "local",
            "n_concurrent_trials": slots,
            "retry": {"max_retries": 3, "wait_multiplier": 2.5,
                      "min_wait_sec": 60, "max_wait_sec": 300},
        },
        "environment": {"type": "docker", "delete": True},
        "agents": [{
            "name": "terminus-2",
            "model_name": f"openai/{model}",
            "override_timeout_sec": timeout_sec,
            "kwargs": {
                "api_base": api_base,
                "temperature": temperature,
                "model_info": {
                    "max_tokens": n_ctx,
                    "max_input_tokens": n_ctx - max_output,
                    "max_output_tokens": max_output,
                    "input_cost_per_token": 0.0,
                    "output_cost_per_token": 0.0,
                },
            },
        }],
        "datasets": [{"name": "terminal-bench", "version": "2.0", "registry": {}}],
    }
    if extra_body:  # e.g. {"chat_template_kwargs": {"reasoning_effort": "none"}}
        cfg["agents"][0]["kwargs"]["llm_kwargs"] = {"extra_body": extra_body}
    return cfg


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--api-base", required=True, help="e.g. http://100.123.218.1:8091/v1")
    p.add_argument("--name", required=True, help="config/job name, e.g. t2-qwen3.8-27b-q4ks-local")
    p.add_argument("--model", help="served model id (default: probed)")
    p.add_argument("--n-ctx", type=int, help="context window (default: probed)")
    p.add_argument("--slots", type=int, help="concurrent trials (default: probed slots or 1)")
    p.add_argument("--timeout-sec", type=int, default=3600)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-output", type=int, default=8192)
    p.add_argument("--extra-body", type=json.loads,
                   help='JSON merged into every request, e.g. \'{"chat_template_kwargs": {"reasoning_effort": "none"}}\'')
    p.add_argument("--harbor-dir", type=Path, default=HARBOR_DIR)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    api_base = args.api_base.rstrip("/")
    probed = probe_server(api_base)
    logger.info(f"probed: {probed or 'nothing (server unreachable?)'}")

    model = args.model or probed.get("model")
    n_ctx = args.n_ctx or probed.get("n_ctx")
    if not model or not n_ctx:
        logger.error("could not determine --model and/or --n-ctx; pass them explicitly")
        return 1
    slots = args.slots or probed.get("slots") or 1

    cfg = build_config(args.name, model, api_base, n_ctx, slots,
                       args.timeout_sec, args.temperature, args.max_output,
                       args.extra_body)
    out = args.harbor_dir / "configs" / f"{args.name}.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    logger.success(f"wrote {out} (model={model}, n_ctx={n_ctx}, concurrency={slots})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
