"""The old S1 + S2 (the 53.7% arm: 0804 System2 checkpoint-17124, language steering, final-milestone retry) on the
same target episodes as ``run.py``, through openpi's unchanged combined_eval.py -- the comparison for the new System2.

    MUJOCO_GL=egl ~/micromamba/envs/robocasa/bin/python -m selfimprove.s1s2eval.baseline_old \\
        --out /mnt/ssd1/self_improve_runs/eval_s1s2/<name> --s1-ckpt <dir> --s2-ckpt <dir> --s2-port 8101 \\
        [--per-task 2] [--shard 0/2]

Each episode: ``combined_eval.py --lerobot-dir <task> --episodes <i> <FLEET_FLAGS>`` (selfimprove/eval/target.py's
flags for the 53.7% arm); results under <out>/combine/<method>/<Task>__target__episode_NNNNNN/episode.json.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

from ..eval.target import FLEET_FLAGS
from .run import TARGET_DATA, lerobot_dir  # noqa: F401

OPENPI = Path(os.environ.get("SI_OPENPI_DIR", "~/openpi-si")).expanduser()
METHOD = "old_s2_0804_inst_retry"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--s1-ckpt", type=Path, required=True)
    ap.add_argument("--s2-ckpt", type=Path, required=True)
    ap.add_argument("--s1-port", type=int, default=8060)
    ap.add_argument("--s2-port", type=int, default=8101)
    ap.add_argument("--per-task", type=int, default=2)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--shard", default="0/1")
    args = ap.parse_args(argv)
    import sys

    sys.path.insert(0, str(OPENPI / "examples" / "robocasa"))
    os.environ.setdefault("SYS2_REPO", str(Path("~/sys2_train_eval").expanduser()))
    import combined_eval as CE

    tasks = [t for t in args.tasks.split(",") if t] or sorted(CE.TARGET_EVAL_EPISODES)
    units = [(t, i) for t in tasks for i in CE.TARGET_EVAL_EPISODES[t][:args.per_task]]
    si, sn = (int(x) for x in args.shard.split("/"))
    out_root = args.out / "combine"
    norm = args.s1_ckpt / "assets" / "robocasa_system1" / "norm_stats.json"
    env = dict(os.environ, MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", OPENPI_REPO=str(OPENPI),
               SYS2_REPO=os.environ["SYS2_REPO"])
    for n, (task, ep) in enumerate(units[si::sn], 1):
        done = out_root / METHOD / f"{task}__target__episode_{int(ep):06d}" / "episode.json"
        if done.exists() and "termination" in json.loads(done.read_text()):
            continue
        cmd = [sys.executable, "examples/robocasa/combined_eval.py", "--lerobot-dir", str(lerobot_dir(task)),
               "--episodes", str(int(ep)), "--s1-dir", str(args.s1_ckpt), "--s2-dir", str(args.s2_ckpt),
               "--s1-port", str(args.s1_port), "--s2-port", str(args.s2_port), "--norm-stats", str(norm),
               "--out-root", str(out_root), "--method", METHOD, *FLEET_FLAGS]
        log = args.out / "logs" / f"{task}__{ep}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "ab") as fh:
            subprocess.run(cmd, cwd=str(OPENPI), env=env, stdout=fh, stderr=subprocess.STDOUT, timeout=7200)
        found = sorted((out_root / METHOD).glob(f"{task}__*__episode_{int(ep):06d}/episode.json"))
        d = json.loads(found[0].read_text()) if found else {}
        print(f"[{n}] {task} ep{ep}: success={d.get('episode_success')} term={d.get('termination')} "
              f"turns={d.get('n_turns')} rules={d.get('n_rule_interventions')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
