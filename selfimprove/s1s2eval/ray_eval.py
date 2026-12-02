"""The old and the new S1 + S2 on the target split, on a Ray eval cluster: one arm per Ray job, same episodes.

    # on the eval cluster's head (a Ray job; see scripts/s1s2eval_submit.sh) or --local on this machine
    python -m selfimprove.s1s2eval.ray_eval --arm new --s2-ckpt <s3 uri> --run <name> [--nodes 16] [--per-task 30]
        [--tasks A,B] [--steer full] [--local]

Arms:
- ``old``: openpi's combined_eval.py with the 53.7% arm's flags (selfimprove/eval/target.py's EvalNode.run_unit,
  unchanged) -- the 0804 System2 in its own format;
- ``new``: the new loop (``selfimprove.s1s2eval.run --unit``) -- the self-improvement System2, the ongoing milestone
  view, the step table, steering through the adapter.

Both: S1 270k (``--s1-ckpt``), each GPU a stack (S1 server + its S2 vLLM + one episode at a time, the eval node of
selfimprove/eval/target.py), the episodes ``TARGET_EVAL_EPISODES`` (first ``--per-task`` of each task's 30). Every
episode goes to ``s3://.../self_improve/eval_s1s2/<run>/<arm>/<Task>__target__episode_NNNNNN/``; the summary
(``summary.json``, ``_status.json``) next to them. ``download_local()`` brings 5 episodes per task to this machine.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

from .. import s3
from ..config import Config
from ..eval import target as TG

S3_ROOT = "s3://tri-ml-datasets-uw2/yinpeidai/self_improve/eval_s1s2"
S1_270K = ("s3://tri-ml-datasets-uw2/yinpeidai/openpi/checkpoints/f0717-270k-bs512-progact/pi05_robocasa_system1/"
           "f0717-270k-bs512-progact__progact_granfine_verbsimp_noexec/269999")
HERE = Path(__file__).resolve().parents[2]


class S1S2Node(TG.EvalNode):
    """An eval stack (S1 server + S2 vLLM on one GPU, from EvalNode) that runs either loop for one episode."""

    def run_new(self, task: str, episode: int, attempt: int = 1, *, upload_uri: str, steer: str = "full",
                mode: str = "s1s2", est_source: str = "table") -> dict:
        t0 = time.time()
        out = self.dir / "s1s2eval"
        flat = f"{task}__target__episode_{int(episode):06d}"
        cmd = [self.robocasa_python, "-m", "selfimprove.s1s2eval.run", "--out", str(out), "--unit", f"{task}:{int(episode)}",
               "--lerobot-dir", self.lerobot_dir(task), "--s1-port", str(self.s1_port), "--s2-port", str(self.s2_port),
               "--s1-ckpt", str(self.s1_dir), "--steer", steer, "--mode", mode, "--s3", "none", "--est-source", est_source]
        env = dict(os.environ, MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", CUDA_VISIBLE_DEVICES=self.gpu,
                   SI_OPENPI_DIR=str(self.openpi), SYS2_REPO=str(self.sys2), PYTHONPATH=str(HERE))
        res = {"task": task, "episode": int(episode), "attempt": attempt, "node": self.name}
        with open(self.dir / f"{flat}.new.log", "ab") as fh:
            try:
                subprocess.run(cmd, cwd=str(HERE), env=env, stdout=fh, stderr=subprocess.STDOUT,
                               timeout=float(self.e.get("episode_timeout_s", 7200)))
            except subprocess.TimeoutExpired:
                res["error"] = "timeout"
        doc_path = out / flat / "episode.json"
        if not doc_path.exists():
            return {**res, "status": "failed", "error": res.get("error", "no episode.json"),
                    "seconds": round(time.time() - t0, 1)}
        doc = json.loads(doc_path.read_text())
        if doc.get("error"):  # the job log shows why (the node's scratch goes with the node)
            res["error"] = str(doc.get("error"))[:500]
            res["traceback"] = str(doc.get("traceback") or "")[-1500:]
            print(f"{flat}: {res['error']}\n{res['traceback']}", flush=True)
        res.update(status="error" if doc.get("error") else "ok", success=bool(doc.get("episode_success")),
                   termination=doc.get("termination"), turns=doc.get("n_turns"), seconds=doc.get("seconds"),
                   rule_interventions=doc.get("n_rule_interventions"), decisions=doc.get("decisions"))
        if res["status"] == "ok":
            s3.sync_up(doc_path.parent, upload_uri, delete=True)
            res["uri"] = upload_uri
            import shutil

            shutil.rmtree(doc_path.parent, ignore_errors=True)
        return res


def run(cfg: Config, *, arm: str, s1_ckpt: str, s2_ckpt: str, run_name: str, nodes: int, per_task: int,
        tasks: list[str] | None, steer: str, local: bool, request_gpus: int | None = None,
        est_source: str = "table") -> dict:
    import ray

    from ..pool import run_pool

    prefix = f"{S3_ROOT}/{run_name}/{arm}"
    all_units = [u for u in TG.units() if (not tasks or u["task"] in set(tasks))]
    if per_task < 30:
        keep = {}
        for u in all_units:
            keep.setdefault(u["task"], []).append(u)
        all_units = [u for t in keep for u in keep[t][:per_task]]
    done = {}
    for uri, _ in s3.iter_keys(prefix + "/"):
        if uri.endswith("/episode.json"):
            rel = uri[len(prefix) + 1:].split("/")
            if len(rel) == 2:
                done[rel[0]] = uri
    flat = lambda u: f"{u['task']}__target__episode_{int(u['episode']):06d}"  # noqa: E731
    results = []
    for name, uri in done.items():
        doc = s3.read_json(uri, default={}) or {}
        task, ep = name.split("__target__episode_")
        results.append({"task": task, "episode": int(ep), "status": "ok", "success": bool(doc.get("episode_success")),
                        "termination": doc.get("termination"), "uri": uri.rsplit("/", 1)[0],
                        "decisions": doc.get("decisions")})
    todo = [u for u in all_units if flat(u) not in done]
    groups = TG.task_groups()
    print(f"{run_name}/{arm}: {len(all_units)} episodes, {len(done)} done, {len(todo)} to run; S2 {s2_ckpt}", flush=True)
    env_vars = {"SELFIMPROVE_AWS_REGION": cfg.region}
    for name in ("SI_OPENPI_DIR", "SI_OPENPI_PYTHON", "SI_EVAL_ROBOCASA_PYTHON", "SI_SYS2_DIR", "SI_TARGET_DATA",
                 "SI_NODE_DIR", "SI_HEXASHELL_ROOT"):
        if os.environ.get(name):
            env_vars[name] = os.environ[name]
    meta = {"arm": arm, "s1_ckpt": s1_ckpt, "s2_ckpt": s2_ckpt, "steer": steer, "est_source": est_source,
            "units": len(all_units),
            "per_task": per_task, "started": time.strftime("%F %T")}
    s3.write_json(f"{prefix}/run.json", meta)
    if todo:
        if local:
            env_vars["SELFIMPROVE_AWS_PROFILE"] = cfg.get("aws_profile") or ""
            ray.init(runtime_env={"env_vars": env_vars}, include_dashboard=False)
            nodes = min(nodes, int(ray.cluster_resources().get("GPU", 0)) or 1)
        else:
            ray.init(address="auto")
        RayNode = ray.remote(num_gpus=1)(S1S2Node)
        e = cfg["eval"]
        label = f"s1s2eval-{run_name}-{arm}"
        t0 = time.time()

        def on_result(u, res):
            results.append(res)
            if res.get("error"):
                print(f"{flat(u)} {res.get('status')}: {res.get('error')}\n{res.get('traceback', '')}", flush=True)

        def on_status(inflight, ready):
            s = TG.summarize(results, groups)
            snap = {k: v for k, v in s.items() if isinstance(v, (int, float))}
            snap.update(progress=round(s["episodes"] / max(1, len(all_units)), 4), running=inflight, nodes=ready,
                        elapsed_h=round((time.time() - t0) / 3600, 2))
            s3.write_json(f"{prefix}/_status.json", {**snap, "updated": time.strftime("%F %T")})

        def submit(node, u, a):
            uri = f"{prefix}/{flat(u)}"
            if arm == "old":
                return node.run_unit.remote(u["task"], u["episode"], a, upload_uri=uri)
            return node.run_new.remote(u["task"], u["episode"], a, upload_uri=uri, steer=steer, est_source=est_source)

        run_pool(make_node=lambda: RayNode.options(max_concurrency=int(e.get("stacks_per_gpu", 1)) + 2).remote(
                     cfg.raw, s1_ckpt, s2_ckpt, label),
                 units=todo, key=flat, submit=submit, ok=lambda r: r.get("status") == "ok", n_nodes=nodes,
                 slots=int(e.get("stacks_per_gpu", 1)), on_result=on_result, on_status=on_status,
                 request_gpus=False if local else (request_gpus or True))
    summary = TG.summarize(results, groups)
    summary.update(meta, finished=time.strftime("%F %T"))
    s3.write_json(f"{prefix}/summary.json", summary)
    if summary["episodes"] >= len(all_units):
        s3.write_json(f"{prefix}/_DONE", summary)
    return summary


def download_local(run_name: str, arm: str, dest: Path, per_task: int = 5) -> int:
    """5 episodes per task of a finished arm to this machine (for the site); everything stays on S3."""
    prefix = f"{S3_ROOT}/{run_name}/{arm}"
    names = sorted({uri[len(prefix) + 1:].split("/")[0] for uri, _ in s3.iter_keys(prefix + "/")
                    if uri.endswith("/episode.json")})
    by: dict[str, list[str]] = {}
    for n in names:
        by.setdefault(n.split("__target__")[0], []).append(n)
    picked = [n for t in by for n in sorted(by[t], key=lambda x: int(x.rsplit("_", 1)[1]))[:per_task]]
    for n in picked:
        s3.sync_down(f"{prefix}/{n}", dest / arm / n)
    for f in ("summary.json", "run.json"):
        try:
            (dest / arm).mkdir(parents=True, exist_ok=True)
            (dest / arm / f).write_text(json.dumps(s3.read_json(f"{prefix}/{f}", default={}), indent=1))
        except Exception:  # noqa: BLE001
            pass
    return len(picked)


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--arm", choices=("old", "new"), required=True)
    ap.add_argument("--s1-ckpt", default=S1_270K)
    ap.add_argument("--s2-ckpt", required=True)
    ap.add_argument("--run", required=True, help="the run's name (its S3 folder)")
    ap.add_argument("--nodes", type=int, default=16)
    ap.add_argument("--per-task", type=int, default=30)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--steer", default="full")
    ap.add_argument("--est-source", choices=("table", "s1est"), default="table")
    ap.add_argument("--local", action="store_true")
    ap.add_argument("--request-gpus", type=int, default=None, help="the cluster-wide GPU request (the sum over the arms "
                                                                   "running at once); default: --nodes")
    ap.add_argument("--set", action="append", default=[], help="config overrides, e.g. eval.s2_gpu_run_args=...")
    args = ap.parse_args(argv)
    cfg = Config.load(args.config, args.set)
    s3.configure(cfg.get("aws_profile") if args.local else None, cfg.region)
    print(json.dumps(run(cfg, arm=args.arm, s1_ckpt=args.s1_ckpt, s2_ckpt=args.s2_ckpt, run_name=args.run,
                         nodes=args.nodes, per_task=args.per_task, tasks=[t for t in args.tasks.split(",") if t] or None,
                         steer=args.steer, local=args.local, request_gpus=args.request_gpus,
                         est_source=args.est_source), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
