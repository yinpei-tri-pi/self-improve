"""Submit a selfimprove.s1s2eval.ray_eval arm as a Ray job to the eval cluster (the scheduler's runtime env: this
repo as the working dir, the nodes' paths from cluster.job_env).

    .venv/bin/python scripts/s1s2eval_submit.py --arm new --s2-ckpt <uri> --run <name> [--nodes 16] [--request-gpus 48]
        [--per-task 30] [--tasks A,B] [--address http://<head>:8265]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    from selfimprove.config import Config

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--address", default="")
    ap.add_argument("--module", default="selfimprove.s1s2eval.ray_eval", help="the driver module (ray_eval, ray_pilot)")
    ap.add_argument("--cluster", choices=("eval", "rollout"), default="eval")
    ap.add_argument("rest", nargs=argparse.REMAINDER, help="the driver arguments (after --)")
    args, extra = ap.parse_known_args()
    cfg = Config.load(args.config, [])
    c = cfg.get("cluster") or {}
    address = args.address
    if not address:
        ip = subprocess.run([str(ROOT / ".venv/bin/ray"), "get-head-ip", str(ROOT / c[f"{args.cluster}_config"])],
                            capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]
        address = f"http://{ip}:8265"
    runtime_env = {"working_dir": str(ROOT), "excludes": [".venv", "wandb", "*.tar", ".git", "docs", "site", "site/**"],
                   "env_vars": {k: str(v) for k, v in (c.get("job_env") or {}).items()}}
    cmd = [str(ROOT / ".venv/bin/ray"), "job", "submit", "--address", address, "--no-wait",
           "--runtime-env-json", json.dumps(runtime_env), "--", c.get("head_python", "python"),
           "-m", args.module, *[a for a in extra + args.rest if a != "--"]]
    r = subprocess.run(cmd, capture_output=True, text=True)
    out = r.stdout + r.stderr
    job = next((line.split("'")[1] for line in out.splitlines() if "submitted successfully" in line and "'" in line), None)
    print(json.dumps({"address": address, "job_id": job, "returncode": r.returncode}))
    if job is None:
        print(out[-3000:])
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
