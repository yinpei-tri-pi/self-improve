"""S1 + S2 + Harness (HexaShell's S2 pilot) on the target split's start states, on a Ray cluster with HexaShell nodes.

    # a Ray job on the ROLLOUT cluster's head (its nodes have HexaShell, SAM3 and the simulator venvs):
    python -m selfimprove.s1s2eval.ray_pilot --config configs/dev120.yaml --s1-ckpt <s3> --s2-ckpt <s3> --run <name> \
        --episodes 30-32 [--tasks A,B] [--seen-only] --grid 'tau=0.5,0.7;cooldown=3;cap=4' [--nodes 12]

Each node (one GPU) is a rollout node (``selfimprove.rollout.node.RolloutNode``: the S1 server, SAM3, warm simulator
slots) plus System2's vLLM (the eval image's ``serve_system2_vllm.sh``, as ``selfimprove.eval.target.EvalNode``) and
the target split's recorded first states (``sim_states/v1.0/target``: HexaShell's split ``demo`` with seed n = the
task's n-th recording = the held-out eval's episode n, checked on 48 tasks x 35 episodes). An episode is
``python -m hexashell.benches.robocasa.pilot`` with the grid point's ``pilot_*`` settings and the rollouts'
``hexashell_sets`` (Astra's model and effort). Results: ``s3://.../eval_s1s2h/<run>/<setting>/<Task>__target__episode_NNNNNN/``
(the HexaShell record: pilot.json, result.json, takeovers/), ``<setting>/summary.json`` and the run's ``run.json``.

Tuning uses episodes 30-34 (not in the held-out 30) of the seen tasks only (``--seen-only``): composite_unseen is
never used for development.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from .. import s3
from ..config import Config
from ..rollout.node import RolloutNode

S3_ROOT = "s3://tri-ml-datasets-uw2/yinpeidai/self_improve/eval_s1s2h"
TARGET_STATES = "s3://tri-ml-datasets-uw2/yinpeidai/self_improve/sim_states/v1.0/target"
S2_IMAGE = "124224456861.dkr.ecr.us-west-2.amazonaws.com/yinpeidai-system2-train:eval-20260804-vllm-tilelang012"
HERE = Path(__file__).resolve().parents[2]
KEYS = {"tau": "pilot_tau", "cooldown": "pilot_cooldown", "cap": "pilot_max_takeovers", "turns": "pilot_takeover_turns"}


def grid(spec: str) -> list[dict]:
    """'tau=0.5,0.7;cooldown=3' -> [{'tau': 0.5, 'cooldown': 3}, {'tau': 0.7, 'cooldown': 3}]; grids joined by '|'
    are added up ('cap=0 | cooldown=3;cap=2,4,8': the baseline and three settings)."""
    out = []
    for one in spec.split("|"):
        axes = []
        for part in [p for p in one.split(";") if p.strip()]:
            k, vs = part.split("=", 1)
            axes.append([(k.strip(), float(v) if "." in v else int(v)) for v in vs.split(",")])
        for c in (itertools.product(*axes) if axes else [()]):
            if dict(c) not in out:
                out.append(dict(c))
    return out or [{}]


def setting_name(g: dict) -> str:
    return "_".join(f"{k}{v}" for k, v in g.items()) or "default"


class PilotNode(RolloutNode):
    """A rollout node with System2's vLLM next to S1, playing pilot episodes from the target split's start states."""

    def __init__(self, cfg: dict, s1_ckpt: str, s2_ckpt: str, label: str):
        cfg = json.loads(json.dumps(cfg))
        r = cfg["rollout"]
        p = cfg.get("pilot") or {}
        r.update(split="demo", include_tasks=[], slots_per_gpu=int(p.get("slots_per_gpu", 2)),
                 s1_mem_gb=float(p.get("s1_mem_gb", r.get("s1_mem_gb", 20))), score={"enabled": False})
        self.p = p
        self.label = label
        self.s2_ckpt = s2_ckpt
        self._docker = self._docker_cmd()
        self._clear_stale_s2(self._docker, self._gpu())   # before S1 / SAM3 load: stale containers hold the GPU
        super().__init__(cfg, 0, s1_ckpt, node_name=None)   # S1 + SAM3 (+ checks), slots start lazily
        self._ensure_clip_deps()
        self.paths.machine["HEXASHELL_ROBOCASA_DEMOS"] = str(self._target_states())
        self.s2_port = self._start_s2()

    # -- setup -----------------------------------------------------------------------------------------------
    def _ensure_clip_deps(self) -> None:
        """System2's clips are encoded with imageio's bundled ffmpeg (the nodes may have no ffmpeg)."""
        py = self.paths.hexashell_python
        if subprocess.run([py, "-c", "import imageio, imageio_ffmpeg"], capture_output=True).returncode != 0:
            uv = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
            subprocess.run([uv, "pip", "install", "-q", "--python", py, "imageio", "imageio-ffmpeg"], check=True)
            self.note("installed imageio + imageio-ffmpeg in the policy venv")

    def _target_states(self) -> Path:
        dest = Path("/mnt/data/sim_states/v1.0/target") if os.path.isdir("/mnt/data") else self.paths.scratch / "target_states"
        marker = dest / ".complete"
        if not marker.exists():
            self.note("syncing the target split's first states")
            s3.sync_down(TARGET_STATES, dest)
            marker.write_text(TARGET_STATES)
        return dest

    def _fetch_s2(self) -> Path:
        local = self.paths.scratch / "ckpts" / hashlib.sha1(self.s2_ckpt.encode()).hexdigest()[:12]
        if not (local / ".complete").exists():
            s3.sync_down(self.s2_ckpt, local, excludes=("global_step*", "*.pt", "rng_state*"))
            (local / ".complete").write_text(self.s2_ckpt)
        return local

    def _start_s2(self) -> int:
        import socket
        import urllib.request

        from ..rollout.node import Proc

        dk = self._docker
        sudo = dk[0] == "sudo"
        if subprocess.run(dk + ["image", "inspect", S2_IMAGE], capture_output=True).returncode != 0:
            self.note("pulling the System2 vLLM image")
            pw = subprocess.run(["aws", "ecr", "get-login-password", "--region", "us-west-2"], capture_output=True,
                                text=True, check=True).stdout
            subprocess.run(dk + ["login", "--username", "AWS", "--password-stdin", S2_IMAGE.split("/")[0]],
                           input=pw, text=True, capture_output=True, check=True)
            subprocess.run(dk + ["pull", "-q", S2_IMAGE], check=True, capture_output=True)
        bin_dir = self.dir / "bin"   # serve_system2_vllm.sh calls `docker`: through sudo where the user is not in the group
        bin_dir.mkdir(parents=True, exist_ok=True)
        (bin_dir / "docker").write_text("#!/bin/bash\nexec " + " ".join(dk) + ' "$@"\n')
        (bin_dir / "docker").chmod(0o755)
        if not sudo:
            shutil.rmtree(bin_dir, ignore_errors=True)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        sys2 = Path(os.path.expanduser(os.environ.get("SI_SYS2_DIR", "~/sys2_train_eval")))
        self.s2_name = f"si-pilot-s2-g{self.gpu}-{port}"
        env = dict(os.environ, PATH=f"{bin_dir}:{os.environ.get('PATH', '')}", MODEL_DIR=str(self._fetch_s2()),
                   GPU=self.gpu, GPU_FRAC=str(self.p.get("s2_gpu_frac", 0.3)), PORT=str(port), NAME=self.s2_name,
                   MEDIA_DIR=str(self.dir / "media"), LOG_DIR=str(self.dir))
        if self.p.get("s2_gpu_run_args"):
            env["GPU_RUN_ARGS"] = str(self.p["s2_gpu_run_args"]).format(gpu=self.gpu)
        self.s2 = Proc(["bash", str(sys2 / "scripts/serve_system2_vllm.sh")], env=env, cwd=sys2,
                       log=self.dir / "logs" / "s2_server.log")
        deadline = time.time() + 3600
        while True:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=10) as r:
                    self.s2_model = json.loads(r.read())["data"][0]["id"]
                break
            except Exception:  # noqa: BLE001
                if not self.s2.alive() or time.time() > deadline:
                    text = self.s2.log.read_text(errors="replace") if self.s2.log.exists() else ""
                    errs = [ln for ln in text.splitlines() if any(w in ln for w in ("Error", "error:", "CUDA", "memory", "FATAL"))]
                    tail = "\n".join(errs[-12:]) + "\n...\n" + text[-800:]
                    raise RuntimeError(f"S2 vLLM failed (exit {self.s2.p.poll()}; {self.s2.log}):\n{tail}") from None
                time.sleep(10)
        self.note(f"System2 ready :{port} ({self.s2_model})")
        return port

    @staticmethod
    def _docker_cmd() -> list[str]:
        real = shutil.which("docker") or "/usr/bin/docker"   # the real binary: the wrapper below must not call itself
        return [real] if subprocess.run([real, "info"], capture_output=True).returncode == 0 else ["sudo", "-n", real]

    @staticmethod
    def _clear_stale_s2(dk: list[str], gpu: str) -> None:
        """S2 containers an earlier actor on this GPU left behind (a stopped job kills its actors, not their docker
        containers): they hold the GPU's memory, so this node's SAM3 / vLLM would fail to start. Containers are named
        by GPU (si-pilot-s2-g<gpu>-<port>); the older unnamed-GPU ones (si-pilot-s2-<port>) are all stale."""
        import re

        names = subprocess.run(dk + ["ps", "-a", "--format", "{{.Names}}"], capture_output=True, text=True).stdout.split()
        stale = [n for n in names if n.startswith(f"si-pilot-s2-g{gpu}-") or re.fullmatch(r"si-pilot-s2-\d+", n)]
        if stale:
            subprocess.run(dk + ["rm", "-f", *stale], capture_output=True)
            print(f"gpu {gpu}: removed stale System2 containers {stale}", flush=True)
            time.sleep(5)

    # -- episodes --------------------------------------------------------------------------------------------
    def run_pilot(self, task: str, episode: int, setting: dict, attempt: int = 1, *, upload_uri: str) -> dict:
        slot = self.free.get()
        t0 = time.time()
        out = {"task": task, "episode": int(episode), "attempt": attempt, "node": self.name, "setting": setting}
        p = self.paths
        try:
            slot.ensure()
            if setting.get("hexashell"):   # plain HexaShell: Astra plans the episode, System1 runs its steps (no System2)
                return self._run_hexashell(slot, task, int(episode), out, t0, upload_uri)
            run_dir = self.dir / "pilot" / f"{task}_e{episode}_{setting_name(setting)}_{attempt}"
            cmd = [p.hexashell_python, "-m", "hexashell.benches.robocasa.pilot", "--task", task, "--seed", str(int(episode)),
                   "--split", "demo", "--out", str(run_dir), "--python", p.robocasa_python, "--sim-socket", slot.sock]
            if p.robocasa_env:
                cmd += ["--env-file", p.robocasa_env]
            sets = [s for s in self.hexashell_sets() if not s.startswith(("start_",))]
            sets += ["pilot=s2", f"s2_url=http://127.0.0.1:{self.s2_port}", f"s2_model={self.s2_model}"]
            sets += [f"{KEYS[k]}={v}" for k, v in setting.items() if k in KEYS]
            for s in sets:
                cmd += ["--set", s]
            env = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")}
            env.update({k: v for k, v in p.machine.items() if k.startswith("HEXASHELL_")})
            env.update(PYTHONUNBUFFERED="1", SI_SELFIMPROVE_DIR=str(HERE), SI_OPENPI_DIR=str(p.openpi),
                       SYS2_REPO=os.path.expanduser(os.environ.get("SI_SYS2_DIR", "~/sys2_train_eval")))
            log = self.dir / "logs" / f"pilot_{task}_e{episode}_{setting_name(setting)}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            with open(log, "ab") as fh:
                try:
                    r = subprocess.run(cmd, env=env, cwd=str(p.hexashell), stdout=subprocess.PIPE, stderr=fh,
                                       timeout=float(self.p.get("episode_timeout_s", 9000)))
                    stdout = r.stdout.decode(errors="replace")
                except subprocess.TimeoutExpired as exc:
                    stdout = (exc.stdout or b"").decode(errors="replace")
                    out["error"] = "timeout"
            summary = {}
            for line in reversed(stdout.strip().splitlines()):
                try:
                    summary = json.loads(line)
                    break
                except ValueError:
                    continue
            slot.served += 1
            record = Path(summary["record"]) if summary.get("record") else None
            if record is None or not (record / "result.json").exists():
                tail = log.read_text(errors="replace")[-1500:] if log.exists() else ""
                print(f"{task} e{episode} {setting}: no record\n{tail}", flush=True)
                slot.restart("no record")
                return {**out, "status": "failed", "error": out.get("error", "no record"), "log_tail": tail,
                        "seconds": round(time.time() - t0, 1)}
            out.update({k: summary.get(k) for k in ("success", "end", "takeovers", "takeover_steps", "s2_turns",
                                                    "tokens", "decisions", "step", "step_limit", "error")})
            try:   # System2's decisions from its replies (a takeover turn records none of its own)
                pj = json.loads((record / "pilot.json").read_text())
                words = [((t.get("parsed") or {}).get("decision") or "").lower() for t in pj.get("turns") or []]
                out["decisions"] = {d: sum(w == d for w in words) for d in ("model", "expert")}
                (record / "result.json").write_text(json.dumps({**json.loads((record / "result.json").read_text()),
                                                                "decisions": out["decisions"]}, indent=1))
            except Exception:  # noqa: BLE001
                pass
            out["status"] = "error" if summary.get("error") else "ok"
            if summary.get("error"):
                print(f"{task} e{episode} {setting}: {summary['error']}", flush=True)
                slot.restart("episode error")
            s3.sync_up(record, upload_uri, delete=True)
            out["uri"] = upload_uri
            shutil.rmtree(run_dir, ignore_errors=True)
            out["seconds"] = round(time.time() - t0, 1)
            return out
        except Exception as exc:  # noqa: BLE001
            out.update(status="failed", error=f"{type(exc).__name__}: {exc}", seconds=round(time.time() - t0, 1))
            try:
                slot.restart("failure")
            except Exception as exc2:  # noqa: BLE001
                out["restart_error"] = str(exc2)
            return out
        finally:
            self.free.put(slot)

    def _run_hexashell(self, slot, task: str, episode: int, out: dict, t0: float, upload_uri: str) -> dict:
        summary, record = self._play(slot, task, episode)   # RolloutNode's episode (split demo: the target states)
        slot.served += 1
        if record is None:
            slot.restart("no record")
            return {**out, "status": "failed", "error": "no record", "summary": summary, "seconds": round(time.time() - t0, 1)}
        r = json.loads((record / "result.json").read_text())
        out.update(success=bool(r.get("success")), end=r.get("end"), step=r.get("step"), step_limit=r.get("step_limit"),
                   tokens=r.get("tokens") or {}, takeovers=None, takeover_steps=None, error=r.get("errors") or None,
                   demo=(r.get("demo") or {}).get("id"))
        out["status"] = "ok"
        s3.sync_up(record, upload_uri, delete=True)
        out["uri"] = upload_uri
        shutil.rmtree(record, ignore_errors=True)
        out["seconds"] = round(time.time() - t0, 1)
        return out

    def shutdown(self) -> None:
        try:
            subprocess.run(self._docker + ["rm", "-f", self.s2_name], capture_output=True)
        except Exception:  # noqa: BLE001
            pass
        super().shutdown()


# -- summaries -------------------------------------------------------------------------------------------------
def summarize(results: list[dict], price: dict) -> dict:
    """Success, takeovers and Astra's cost (rollout.api_price, $ per 1M tokens: uncached / cached input, output)."""
    done = [r for r in results if r.get("status") == "ok"]
    n = len(done)
    tok = {k: sum(int((r.get("tokens") or {}).get(k) or 0) for r in done) for k in ("prompt", "cached", "completion")}
    usd = ((tok["prompt"] - tok["cached"]) * float(price.get("input", 0)) + tok["cached"] * float(price.get("cached_input", 0))
           + tok["completion"] * float(price.get("output", 0))) / 1e6
    dec = {d: sum(int((r.get("decisions") or {}).get(d) or 0) for r in done) for d in ("model", "expert")}
    by_task: dict = {}
    for r in done:
        by_task.setdefault(r["task"], []).append(bool(r.get("success")))
    return {"episodes": n, "success": round(sum(bool(r.get("success")) for r in done) / max(1, n), 4),
            "takeovers_per_ep": round(sum(int(r.get("takeovers") or 0) for r in done) / max(1, n), 2),
            "takeover_steps_per_ep": round(sum(int(r.get("takeover_steps") or 0) for r in done) / max(1, n), 1),
            "usd_per_ep": round(usd / max(1, n), 3), "usd": round(usd, 2), "tokens": tok, "decisions": dec,
            "per_task": {t: round(sum(v) / len(v), 3) for t, v in sorted(by_task.items())},
            "ends": {e: sum(1 for r in done if r.get("end") == e) for e in {r.get("end") for r in done}},
            "errors": sum(1 for r in results if r.get("status") != "ok")}


def run(cfg: Config, *, s1_ckpt: str, s2_ckpt: str, run_name: str, episodes: list[int], tasks: list[str] | None,
        seen_only: bool, settings: list[dict], nodes: int, request_gpus: int | None) -> dict:
    import sys

    import ray

    from ..pool import run_pool

    sys.path.insert(0, os.path.expanduser(os.environ.get("SI_HEXASHELL_ROOT", "~/HexaShell-s1")))
    from hexashell.benches.robocasa import protocol as P

    sets = ("atomic_seen", "composite_seen") if seen_only else tuple(P.TARGET_SETS)
    all_tasks = [t for s in sets for t, _ in P.TASKS[s]]
    tasks = [t for t in all_tasks if not tasks or t in tasks]
    prefix = f"{S3_ROOT}/{run_name}"
    meta = {"s1_ckpt": s1_ckpt, "s2_ckpt": s2_ckpt, "episodes": episodes, "tasks": tasks, "settings": settings,
            "seen_only": seen_only, "hexashell_sets": cfg["rollout"].get("hexashell_sets"), "started": time.strftime("%F %T")}
    # interleaved (episode, task, setting): every setting advances together, so a partial sweep compares fairly
    if isinstance(episodes, int) or episodes == "heldout":
        from ..eval import target as TG

        held: dict[str, list[int]] = {}
        for u in TG.units():
            held.setdefault(u["task"], []).append(int(u["episode"]))
        if episodes == "heldout":   # the held-out episodes themselves (the final evaluation: 30 per task)
            eps_of = {t: sorted(held[t]) for t in tasks}
            meta["episodes"] = {"rule": "the held-out episodes (selfimprove.eval.target.units)", "per_task": eps_of}
        else:   # N per task: the first N recordings after the task's held-out episodes (tuning)
            eps_of = {t: list(range(max(held[t]) + 1, max(held[t]) + 1 + episodes)) for t in tasks}
            meta["episodes"] = {"rule": f"the first {episodes} recordings after each task's held-out episodes", "per_task": eps_of}
    else:
        eps_of = {t: list(episodes) for t in tasks}
    n_per = max(len(v) for v in eps_of.values())
    units = [{"task": t, "episode": eps_of[t][i], "setting": g} for i in range(n_per) for t in tasks
             for g in settings if i < len(eps_of[t])]
    key = lambda u: f"{setting_name(u['setting'])}/{u['task']}__target__episode_{int(u['episode']):06d}"  # noqa: E731
    if s3.read_json(f"{prefix}/run.json", default=None) is None:
        s3.write_json(f"{prefix}/run.json", meta)
    wanted = {key(u) for u in units}
    # a finished episode: <setting>/<Task>__target__episode_N/pilot.json (a Harness episode) or .../result.json at that
    # depth (also plain HexaShell); takeovers/ sit deeper and are not counted
    done_keys = set()
    for uri, _ in s3.iter_keys(prefix + "/"):
        parts = uri[len(prefix) + 1:].split("/")
        if len(parts) == 3 and parts[2] in ("pilot.json", "result.json"):
            done_keys.add(f"{parts[0]}/{parts[1]}")
    results: list[dict] = []
    done_keys &= wanted   # records of other episodes / settings (an earlier grid) are left out
    for k in done_keys:   # resumed: the finished episodes count from their records
        res = s3.read_json(f"{prefix}/{k}/result.json", default={}) or {}
        sname, flat = k.split("/", 1)
        res = res or {}
        task, ep = flat.split("__target__episode_")
        results.append({"task": task, "episode": int(ep), "setting_name": sname, "status": "ok", **res})
    todo = [u for u in units if key(u) not in done_keys]
    print(f"{run_name}: {len(units)} episodes ({len(settings)} settings x {len(tasks)} tasks x {n_per}), "
          f"{len(units) - len(todo)} done, {len(todo)} to run", flush=True)
    ray.init(address="auto")
    RayNode = ray.remote(num_gpus=1)(PilotNode)
    slots = int((cfg.get("pilot") or {}).get("slots_per_gpu", 2))
    t0 = time.time()

    def write_summaries():
        out = {}
        for g in settings:
            name = setting_name(g)
            rs = [r for r in results if (r.get("setting_name") or setting_name(r.get("setting") or {})) == name]
            out[name] = {"setting": g, **summarize(rs, cfg["rollout"].get("api_price") or {})}
        s3.write_json(f"{prefix}/summary.json", {**out, "_updated": time.strftime("%F %T"),
                                                 "_progress": f"{len(results)}/{len(units)}",
                                                 "_elapsed_h": round((time.time() - t0) / 3600, 2)})
        return out

    def on_result(u, res):
        res["setting_name"] = setting_name(u["setting"])
        results.append(res)
        if res.get("status") != "ok":
            print(f"{key(u)} {res.get('status')}: {res.get('error')}", flush=True)

    run_pool(make_node=lambda: RayNode.options(max_concurrency=slots + 2).remote(cfg.raw, s1_ckpt, s2_ckpt, run_name),
             units=todo, key=key, ok=lambda r: r.get("status") == "ok", n_nodes=nodes, slots=slots,
             submit=lambda node, u, a: node.run_pilot.remote(u["task"], u["episode"], u["setting"], a,
                                                            upload_uri=f"{prefix}/{key(u)}"),
             on_result=on_result, on_status=lambda i, n: write_summaries(), request_gpus=request_gpus or True,
             max_start_failures=4 * nodes)   # a bad node is replaced; the job ends only when many fail
    out = write_summaries()
    if all(v["episodes"] >= sum(len(v2) for v2 in eps_of.values()) for v in out.values()):
        s3.write_json(f"{prefix}/_DONE", {**out, "finished": time.strftime("%F %T")})
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--s1-ckpt", required=True)
    ap.add_argument("--s2-ckpt", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--episodes", default="after:5", help="'heldout' (the held-out 30 per task), 'after:5' (the first 5 "
                                                             "recordings after each task's held-out episodes), '30-32' or '0,1'")
    ap.add_argument("--tasks", default="")
    ap.add_argument("--seen-only", action="store_true")
    ap.add_argument("--grid", default="", help="e.g. 'tau=0.5,0.7;cooldown=3;cap=4'")
    ap.add_argument("--nodes", type=int, default=12)
    ap.add_argument("--request-gpus", type=int, default=None)
    ap.add_argument("--set", action="append", default=[])
    args = ap.parse_args(argv)
    cfg = Config.load(args.config, args.set)
    s3.configure(None, cfg.region)
    e = args.episodes
    eps = ("heldout" if e == "heldout" else int(e.split(":")[1]) if e.startswith("after:") else
           list(range(int(e.split("-")[0]), int(e.split("-")[1]) + 1)) if "-" in e else [int(x) for x in e.split(",")])
    print(json.dumps(run(cfg, s1_ckpt=args.s1_ckpt, s2_ckpt=args.s2_ckpt, run_name=args.run, episodes=eps,
                         tasks=[t for t in args.tasks.split(",") if t] or None, seen_only=args.seen_only,
                         settings=grid(args.grid), nodes=args.nodes, request_gpus=args.request_gpus), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
