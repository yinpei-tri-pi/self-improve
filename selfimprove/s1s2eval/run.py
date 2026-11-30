"""Run the new S1 + S2 evaluation on the target (held-out) split, against running S1 / S2 servers.

    MUJOCO_GL=egl ~/micromamba/envs/robocasa/bin/python -m selfimprove.s1s2eval.run \\
        --out /mnt/ssd1/self_improve_runs/eval_s1s2/<name> --s1-port 8060 --s2-port 8100 \\
        --s1-ckpt <S1 checkpoint dir (its norm stats)> [--per-task 2] [--tasks A,B] [--steer full|general|none]
        [--shard 0/3]

Episodes: the first ``--per-task`` of each target task's 30 evaluation episodes (openpi combined_eval's
TARGET_EVAL_EPISODES, the 53.7% run's list), the scene reset to the recording's first state. Steering arms: ``full``
(mandatory + general + per-task + final-milestone retry: the 53.7% arm), ``general`` (no per-task tier), ``none``.
Results: <out>/<Task>__target__episode_NNNNNN/episode.json (+ the S2 inputs), <out>/summary.json.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
from pathlib import Path

TARGET_DATA = Path(os.environ.get("SI_TARGET_DATA", "~/data/robocasa_dataset/v1.0/target")).expanduser()
ARMS = {"full": {"general": True, "task_tier": True, "last_milestone_retry": True, "enabled": True},
        "general": {"general": True, "task_tier": False, "last_milestone_retry": True, "enabled": True},
        "none": {"general": False, "task_tier": False, "last_milestone_retry": False, "enabled": False}}


def lerobot_dir(task: str) -> Path:
    hits = sorted(glob.glob(str(TARGET_DATA / "*" / task / "*" / "lerobot")))
    if not hits:
        raise FileNotFoundError(f"no target LeRobot data for {task} under {TARGET_DATA}")
    return Path(hits[0])


def summarize(out: Path) -> dict:
    """Success overall and per task set (HexaShell's target sets), episode-weighted."""
    import sys

    sys.path.insert(0, str(Path("~/HexaShell-s1").expanduser()))
    try:
        from hexashell.benches.robocasa import protocol as P  # task -> set

        sets = {t: s for s, ts in P.TASKS.items() for t, _ in ts}  # {set: ((task, horizon), ...)}
    except Exception:  # noqa: BLE001
        sets = {}
    docs = [json.loads(p.read_text()) for p in sorted(out.glob("*__target__episode_*/episode.json"))]
    docs = [d for d in docs if "termination" in d or d.get("error")]
    by_set: dict = {}
    for d in docs:
        by_set.setdefault(sets.get(d["task_name"], "?"), []).append(bool(d.get("episode_success")))
    res = {"episodes": len(docs), "success": round(sum(bool(d.get("episode_success")) for d in docs) / max(1, len(docs)), 4),
           "by_set": {s: {"n": len(v), "success": round(sum(v) / len(v), 4)} for s, v in sorted(by_set.items())},
           "errors": sum(1 for d in docs if d.get("error")),
           "terminations": {t: sum(1 for d in docs if d.get("termination") == t) for t in {d.get("termination") for d in docs}},
           "decisions": {k: sum(d.get("decisions", {}).get(k, 0) for d in docs) for k in ("model", "expert")},
           "rule_interventions": sum(d.get("n_rule_interventions") or 0 for d in docs)}
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--s1-host", default="127.0.0.1")
    ap.add_argument("--s1-port", type=int, default=8060)
    ap.add_argument("--s2-host", default="127.0.0.1")
    ap.add_argument("--s2-port", type=int, default=8100)
    ap.add_argument("--s2-model", default="system2-full")
    ap.add_argument("--s1-ckpt", type=Path, required=True, help="the S1 checkpoint dir served (for its norm stats)")
    ap.add_argument("--per-task", type=int, default=2)
    ap.add_argument("--tasks", default="", help="comma-separated; default: every target task")
    ap.add_argument("--steer", choices=sorted(ARMS), default="full")
    ap.add_argument("--mode", choices=("s1s2", "s1s2h"), default="s1s2")
    ap.add_argument("--shard", default="0/1", help="i/n: this process runs every n-th episode from the i-th")
    ap.add_argument("--resume", action="store_true", help="skip episodes with a finished episode.json")
    args = ap.parse_args(argv)

    from . import episode as E  # the RoboCasa python
    from . import steps as ST

    ce_args = E.CE.build_argparser().parse_args(["--lerobot-dir", "/dev/null"])
    tasks = [t for t in args.tasks.split(",") if t] or sorted(E.CE.TARGET_EVAL_EPISODES)
    units = [(t, i) for t in tasks for i in E.CE.TARGET_EVAL_EPISODES[t][:args.per_task]]
    si, sn = (int(x) for x in args.shard.split("/"))
    units = units[si::sn]
    norm = None
    for cand in (args.s1_ckpt / "assets" / "robocasa_system1" / "norm_stats.json", args.s1_ckpt / "norm_stats.json"):
        if cand.exists():
            raw = json.loads(cand.read_text())
            norm = raw.get("norm_stats", raw)
            break
    s1 = E.CE._wcp.WebsocketClientPolicy(host=args.s1_host, port=args.s1_port)
    s2 = E.S2C.Sys2Client(args.s2_host, args.s2_port, args.s2_model, max_tokens=1024, inline_media=True)
    table = ST.load()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "run.json").write_text(json.dumps({**{k: str(v) for k, v in vars(args).items()}, "units": units,
                                                   "steer_cfg": ARMS[args.steer], "started": time.strftime("%F %T")}, indent=1))
    for n, (task, ep) in enumerate(units, 1):
        done = args.out / f"{task}__target__episode_{int(ep):06d}" / "episode.json"
        if args.resume and done.exists() and "termination" in json.loads(done.read_text()):
            continue
        d = E.run_episode(lerobot_dir(task), ep, s1, s2, args.out, args=ce_args, norm_stats=norm, step_table=table,
                          mode=args.mode, steer_cfg=ARMS[args.steer])
        print(f"[{n}/{len(units)}] {task} ep{ep}: success={d.get('episode_success')} term={d.get('termination')} "
              f"turns={d.get('n_turns')} rules={d.get('n_rule_interventions')} {d.get('seconds')}s"
              + (f" ERROR {d['error']}" if d.get("error") else ""), flush=True)
    print(json.dumps(summarize(args.out)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
