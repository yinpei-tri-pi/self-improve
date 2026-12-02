"""A held-out run made of another run with some tasks taken from a rerun (S3 only; the sources stay as they are).

    AWS_PROFILE=sagemaker .venv/bin/python scripts/s1s2eval_merge.py --base target30_1201_s2base/new \
        --patch target30_1201_s2base_estfix/new --tasks StoreLeftoversInBowl,GetToastedBread,... \
        --out target30_1201_s2base_rules/new

Every episode folder of ``--base`` is copied (server side) except the ``--tasks`` ones, which come from ``--patch``;
then run.json (``merged_from``), summary.json and _DONE are written as selfimprove.s1s2eval.ray_eval writes them.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from selfimprove import s3  # noqa: E402
from selfimprove.eval import target as TG  # noqa: E402

EVAL_ROOT = "s3://tri-ml-datasets-uw2/yinpeidai/self_improve/eval_s1s2"


def episodes(prefix: str) -> dict[str, str]:
    """{episode folder name: its episode.json uri}."""
    out = {}
    for uri, _ in s3.iter_keys(prefix + "/"):
        rel = uri[len(prefix) + 1:].split("/")
        if len(rel) == 2 and rel[1] == "episode.json":
            out[rel[0]] = uri
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", required=True, help="<run>/<arm> under EVAL_ROOT")
    ap.add_argument("--patch", required=True, help="<run>/<arm> with the rerun tasks")
    ap.add_argument("--tasks", required=True, help="comma-separated tasks taken from --patch")
    ap.add_argument("--out", required=True, help="<run>/<arm> to write (must not exist)")
    ap.add_argument("--note", default="")
    args = ap.parse_args(argv)
    tasks = [t for t in args.tasks.split(",") if t]
    base, patch, out = (f"{EVAL_ROOT}/{x}" for x in (args.base, args.patch, args.out))
    if s3.read_json(f"{out}/run.json", default=None) is not None:
        raise SystemExit(f"{out} exists")
    b, p = episodes(base), episodes(patch)
    task_of = lambda name: name.split("__target__episode_")[0]  # noqa: E731
    pick = {n: base for n in b if task_of(n) not in tasks}
    pick.update({n: patch for n in p if task_of(n) in tasks})
    for t in tasks:
        nb, np_ = sum(task_of(n) == t for n in b), sum(task_of(n) == t for n in p)
        if nb != np_:
            raise SystemExit(f"{t}: {nb} episodes in --base, {np_} in --patch")
    if len(pick) != len(b):
        raise SystemExit(f"{len(pick)} episodes picked, --base has {len(b)}")
    print(f"{len(pick)} episodes: {sum(v == patch for v in pick.values())} from {args.patch}, the rest from {args.base}")
    env = {**os.environ}
    for src in (base, patch):
        cmd = ["aws", "s3", "cp", "--recursive", "--only-show-errors", f"{src}/", f"{out}/", "--exclude", "*"]
        for n, s in pick.items():
            if s == src:
                cmd += ["--include", f"{n}/*"]
        subprocess.run(cmd, check=True, env=env)
    results = []
    for n, src in sorted(pick.items()):
        doc = s3.read_json(f"{src}/{n}/episode.json", default={}) or {}
        results.append({"task": task_of(n), "episode": int(n.rsplit("_", 1)[1]), "status": "ok",
                        "success": bool(doc.get("episode_success")), "termination": doc.get("termination"),
                        "decisions": doc.get("decisions")})
    meta = s3.read_json(f"{base}/run.json", default={}) or {}
    pmeta = s3.read_json(f"{patch}/run.json", default={}) or {}
    meta.update(units=len(pick), merged_from={"base": args.base, "patch": args.patch, "patch_tasks": tasks,
                                              "patch_started": pmeta.get("started"), "note": args.note},
                started=meta.get("started"))
    s3.write_json(f"{out}/run.json", meta)
    summary = TG.summarize(results, TG.task_groups())
    summary.update(meta, finished=time.strftime("%F %T"))
    s3.write_json(f"{out}/summary.json", summary)
    s3.write_json(f"{out}/_DONE", summary)
    print(json.dumps({k: summary[k] for k in ("episodes", "overall", "atomic_seen", "composite_seen", "composite_unseen")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
