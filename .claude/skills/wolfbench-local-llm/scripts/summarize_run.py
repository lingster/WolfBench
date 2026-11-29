# /// script
# requires-python = ">=3.11"
# dependencies = ["loguru"]
# ///
"""Print a per-task summary (reward, exception, duration, turns, tokens) for a Harbor job run.

Usage: uv run summarize_run.py <jobs/<name>/<timestamp> dir>
       (a jobs/<name> dir is also accepted; the latest timestamp is used)
"""
import json
import sys
from datetime import datetime
from pathlib import Path

from loguru import logger


def latest_run(path: Path) -> Path:
    """Accept either a run dir or its parent; return the run dir."""
    if (path / "result.json").exists() and (path / "config.json").exists():
        return path
    runs = sorted(p for p in path.iterdir() if (p / "result.json").exists())
    if not runs:
        raise FileNotFoundError(f"no run with result.json under {path}")
    return runs[-1]


def task_row(task_dir: Path) -> dict:
    """Extract the summary fields for one task directory."""
    r = json.loads((task_dir / "result.json").read_text())
    rewards = (r.get("verifier_result") or {}).get("rewards") or {}
    exc = (r.get("exception_info") or {}).get("exception_type") or ""
    secs = None
    if r.get("started_at") and r.get("finished_at"):
        secs = (datetime.fromisoformat(r["finished_at"])
                - datetime.fromisoformat(r["started_at"])).total_seconds()
    traj = task_dir / "agent" / "trajectory.json"
    steps, tokens = 0, 0
    if traj.exists():
        t = json.loads(traj.read_text())
        steps = sum(1 for s in t.get("steps", []) if s.get("source") == "agent")
        fm = t.get("final_metrics") or {}
        tokens = (fm.get("total_prompt_tokens") or 0) + (fm.get("total_completion_tokens") or 0)
    return {"task": task_dir.name.split("__")[0], "reward": rewards.get("reward"),
            "exc": exc, "min": round(secs / 60, 1) if secs else None,
            "turns": steps, "tokens": tokens}


def main() -> int:
    if len(sys.argv) != 2:
        logger.error(__doc__)
        return 1
    run = latest_run(Path(sys.argv[1]))
    rows = [task_row(d) for d in sorted(run.iterdir()) if (d / "result.json").exists()]
    print(f"{'task':34}{'reward':>7}{'min':>7}{'turns':>7}{'tokens':>10}  exception")
    for x in rows:
        print(f"{x['task']:34}{str(x['reward']):>7}{str(x['min']):>7}"
              f"{x['turns']:>7}{x['tokens']:>10}  {x['exc']}")
    passed = sum(1 for x in rows if x["reward"] == 1.0)
    logger.info(f"{run}: {passed}/{len(rows)} passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
