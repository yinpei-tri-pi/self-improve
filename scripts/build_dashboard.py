"""Build ``site/dashboard/``: one page with the whole self-improvement loop of an experiment.

    .venv/bin/python scripts/build_dashboard.py --mock [--exp si_sub50] [--out site/dashboard]

The page reads one state document (``state.json``, also inlined into ``index.html`` so the file opens without a
server; served over http it polls ``state.json`` every minute). The state lists the experiment's iterations, and per
iteration its stages with their status and facts:

- ``rollout``    System1 (the previous iteration's checkpoint) + HexaShell on the development tasks;
- ``preprocess`` the round's S1 and S2 training shards;
- ``s1_train``   System1 continue-trained on the round's shards (the next rollout waits only for this);
- ``s2_train``   System2 trained on its round's S2 training shards + the old set (optional: only the evaluation needs it);
- ``eval``       System1 k + System2 k on the held-out target split.

``--mock`` writes placeholder numbers (real ones where the loop already has them, e.g. round 0's rollout); a collector
reading S3 (each stage's ``_status`` / ``_DONE``) and the training jobs fills the same document.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
S3 = "s3://tri-ml-datasets-uw2/yinpeidai/self_improve"
S1_START = ("s3://tri-ml-datasets-uw2/yinpeidai/openpi/checkpoints/f0717-270k-bs512-progact/pi05_robocasa_system1/"
            "f0717-270k-bs512-progact__progact_granfine_verbsimp_noexec/269999")


def curve(n_points: int, steps: int, start: float, end: float, noise: float, seed: int, upto: int | None = None):
    """A placeholder loss curve: an exponential decay from start toward end with noise, [[step, value], ...]."""
    rnd = random.Random(seed)
    out = []
    for i in range(n_points + 1):
        step = round(steps * i / n_points)
        if upto is not None and step > upto:
            break
        v = end + (start - end) * math.exp(-4.0 * step / steps) + rnd.gauss(0, noise)
        out.append([step, round(max(end * 0.7, v), 4)])
    return out


def mock_state(exp: str) -> dict:
    now = datetime(2026, 11, 25, 12, 0)
    it = lambda k: f"{S3}/{exp}/iter_{k:02d}"  # noqa: E731
    s1_loss_0 = curve(60, 15000, 0.110, 0.052, 0.002, 1, upto=9400)
    s1_val_0 = curve(12, 15000, 0.118, 0.061, 0.0015, 2, upto=9400)
    s2_loss_0 = curve(40, 6000, 1.45, 0.42, 0.02, 3, upto=2100)
    iters = [
        {"k": 0, "label": "round 0",
         "rollout": {"status": "done", "s1_ckpt": "start (270k)", "s1_ckpt_uri": S1_START,
                     "episodes": 1500, "planned": 1500, "success": 0.920, "success_note": "re-scored (fixture fix); 90.3% as recorded",
                     "by_set": {"atomic_seen": 0.841, "composite_seen": 0.921, "pretrain_atomic": 0.951, "pretrain_composite": 0.879},
                     "s1_step_share": 0.843, "turns_mean": 18.3, "prompt_tokens_mean": 566688, "cached_frac": 0.886,
                     "episode_minutes": 3.5, "nodes": 16, "hours": 1.61, "started": "2026-11-24 20:14", "finished": "2026-11-24 21:51",
                     "perturb": "off", "uri": f"{it(0)}/rollout/", "site": "../debug_si_sub50/index.html"},
         "preprocess": {"status": "done", "finished": "2026-11-25 10:31",
                        "s1": {"spans": 17246, "samples": 945469, "shards": 462, "size_gb": 134.2, "episodes_used": 1355,
                               "recovery_spans": 737, "uri": f"{it(0)}/s1_training_shard/"},
                        "s2": {"rows": 26152, "decisions": {"system1": 17382, "expert": 7415}, "closing": 1355,
                               "uri": f"{it(0)}/s2_rows/"}},
         "s1_train": {"status": "running", "job": "yinpei-pi05-robocasa-mn-si-sub50-iter00", "instances": "2 x p5 (16 H100)",
                      "from_ckpt": "start (270k)", "batch": 256, "steps": 15000, "step": 9400, "new_frac": 0.8,
                      "data": "945k rollout samples (80%) + base set (20%)", "lr": "5e-5 flat, EMA 0.999",
                      "started": "2026-11-25 10:50", "eta": "2026-11-25 15:40", "sec_per_step": 1.15,
                      "loss": s1_loss_0, "val_loss": s1_val_0,
                      "ckpts": [{"step": 5000, "uri": f"{it(0)}/s1_ckpts/si-sub50-iter00/4999"}],
                      "ckpt_uri": f"{it(0)}/s1_ckpts/"},
         "s2_train": {"status": "running", "model": "Qwen3-VL-8B", "rows": 26152, "rounds": "0", "epochs": 2,
                      "steps": 6000, "step": 2100, "instances": "1 x p5", "started": "2026-11-25 11:05",
                      "eta": "2026-11-25 14:20", "loss": s2_loss_0, "ckpt_uri": f"{S3}/{exp}/s2_ckpts/iter_00/"},
         "eval": {"status": "waiting", "waits_for": ["s1_train", "s2_train"], "pair": "System1 round 0 + System2 round 0",
                  "split": "target (held out)", "episodes": 1500, "uri": f"{it(0)}/eval/"}},
        {"k": 1, "label": "round 1",
         "rollout": {"status": "waiting", "waits_for": ["s1_train of round 0"], "s1_ckpt": "round 0 (15k)",
                     "planned": 1500, "perturb": "+-30 cm / +-30 deg", "uri": f"{it(1)}/rollout/"},
         "preprocess": {"status": "queued"}, "s1_train": {"status": "queued", "steps": 15000},
         "s2_train": {"status": "queued", "model": "Qwen3-VL-8B", "rounds": "0-1"},
         "eval": {"status": "queued", "pair": "System1 round 1 + System2 round 1"}},
        {"k": 2, "label": "round 2",
         "rollout": {"status": "queued", "s1_ckpt": "round 1", "planned": 1500, "perturb": "+-30 cm / +-30 deg"},
         "preprocess": {"status": "queued"}, "s1_train": {"status": "queued", "steps": 15000},
         "s2_train": {"status": "queued", "model": "Qwen3-VL-8B", "rounds": "0-2"},
         "eval": {"status": "queued", "pair": "System1 round 2 + System2 round 2"}},
    ]
    baseline = {"label": "start: System1 270k + System2 (language steering)", "success": 0.537,
                "by_set": {"atomic_seen": 0.62, "composite_seen": 0.55, "composite_unseen": 0.41},
                "note": "placeholder from the fleet's target-split run; to be re-measured with the fixture fix"}
    # trends: the start point and each iteration (None: not yet)
    trends = {
        "iterations": ["start", "round 0", "round 1", "round 2"],
        "rollout_success": [None, 0.920, None, None],
        "s1_step_share": [None, 0.843, None, None],
        "prompt_tokens_k": [None, 566.7, None, None],
        "eval_success": [0.537, None, None, None],
    }
    return {"exp": exp, "mock": True, "updated": now.strftime("%Y-%m-%d %H:%M"),
            "title": "Self-improvement loop", "subtitle": "subset validation: 50 development tasks (17 target), 30 recorded episodes per task per round",
            "config": {"tasks": 50, "target_tasks": 17, "held_out": "16 composite_unseen (never trained)",
                       "episodes_per_round": 1500, "rounds": 3, "split": "demo (recorded starts; perturbed from round 1)",
                       "s1_start": S1_START, "s2": "Qwen3-VL-8B, single mode (judge, milestone, decision, subgoal)",
                       "train": "batch 256, 80% rollout / 20% base, 15k steps, ckpts every 5k",
                       "exp_uri": f"{S3}/{exp}/"},
            "now": {"running": [{"k": 0, "stage": "s1_train", "progress": 9400 / 15000, "eta": "15:40"},
                                {"k": 0, "stage": "s2_train", "progress": 2100 / 6000, "eta": "14:20"}],
                    "next": "round 1 rollout starts when System1 round 0 finishes (~15:40)"},
            "baseline": baseline, "trends": trends, "iterations": iters,
            "generated": (now + timedelta(minutes=0)).isoformat()}


# -- live: the real state of an experiment (S3: state.json + every stage's _plan/_status/_DONE/meta, W&B loss) ------------
#: rounds the dashboard shows (placeholders past the configured iterations)
SHOW_ROUNDS = 0  # only the configured rounds (the user, 2026-11-30: no empty placeholders)

MAP = {"done": "done", "running": "running", "submitted": "running", "dry_run": "waiting", "failed": "failed",
       "skipped": "queued", "todo": "waiting", "pending": "queued"}


def _wandb_loss(cfg, k: int) -> list:
    """[[step, loss], ...] of iteration k's S1 training run (W&B, the loop's project; [] when not found)."""
    try:
        import wandb

        key = Path("~/.config/selfimprove/secrets/wandb-api-key").expanduser().read_text().strip()
        w = cfg.get("wandb") or {}
        api = wandb.Api(api_key=key, overrides={"base_url": w.get("base_url") or "https://api.wandb.ai"}, timeout=30)
        from selfimprove.train.launch import exp_name

        name = exp_name(cfg, k)
        runs = [r for r in api.runs(f"{w.get('entity', 'tri')}/{w.get('project', 's1s2-self-improve')}",
                                    filters={"group": cfg.exp_id}, per_page=50)
                if (r.job_type or "") == "s1-train" or name in (r.name or "")]
        if not runs:
            return []
        rows = [h for h in runs[-1].scan_history(keys=["_step", "loss"], page_size=1000) if h.get("loss") is not None]
        step = max(1, len(rows) // 200)  # at most ~200 points
        return [[int(h["_step"]), round(float(h["loss"]), 5)] for h in rows[::step]]
    except Exception:  # noqa: BLE001 - the dashboard shows what it can
        return []


#: every queue a job of the loop may have been submitted to (the user moved S1 / round S2 to spot on 2026-11-28)
ALL_QUEUES = ["fss-vla-p5-48xlarge-us-west-2", "fss-vla-spot-p5-48xlarge-us-west-2"]
_TERMINAL = ("SUCCEEDED", "FAILED")


EVAL_ROOT = "s3://tri-ml-datasets-uw2/yinpeidai/self_improve/eval_s1s2"


def _done_rate(card: dict):
    """A held-out run's success for the curves: only once the run is done (a running run's rate is a partial sample)."""
    return card.get("success") if card.get("status") == "done" else None


def DIAG_LANES(k):
    """The frozen pairings of round k: (config key under dashboard.heldout, label)."""
    return (("s1k_s2base", f"S1 round {k} + S2 base (S2 frozen)"), ("s1base_s2k", f"S1 base + S2 round {k} (S1 frozen)"),
            ("s1k_s2old", f"S1 round {k} + the old 0804 S2 (old pipeline)"))


def _heldout(cfg, ref: str | None, label: str) -> dict:
    """A held-out eval run of selfimprove.s1s2eval (``<run>/<arm>`` under EVAL_ROOT): status, success, per set, the
    S1 / S2 it used, and System2's decisions (the share it gave System1, counted once when the run is done)."""
    from selfimprove import s3

    card = {"status": "queued", "label": label}
    if not ref:
        return card
    prefix = f"{EVAL_ROOT}/{ref}"
    meta = s3.read_json(f"{prefix}/run.json", default=None) or {}
    done = s3.read_json(f"{prefix}/_DONE", default=None)
    live = done or s3.read_json(f"{prefix}/_status.json", default=None) or {}
    card.update(run=ref, uri=f"{prefix}/", s1_ckpt=meta.get("s1_ckpt"), s2_ckpt=meta.get("s2_ckpt"),
                steer=meta.get("steer"), units=meta.get("units") or live.get("units"),
                episodes=live.get("episodes"), success=live.get("overall"),
                by_set={k: live[k] for k in ("atomic_seen", "composite_seen", "composite_unseen") if live.get(k) is not None},
                started=meta.get("started"), finished=(done or {}).get("finished"))
    card["status"] = "done" if done else ("running" if live else ("waiting" if meta else "queued"))
    if done:
        reg = _registry(cfg).get(f"heldout:{ref}") or {}
        if "decisions" not in reg:
            dec = {"model": 0, "expert": 0}
            for uri, _ in s3.iter_keys(prefix + "/"):
                if uri.endswith("/episode.json"):
                    d = (s3.read_json(uri, default={}) or {}).get("decisions") or {}
                    for k2 in dec:
                        dec[k2] += int(d.get(k2) or 0)
            _registry_put(cfg, f"heldout:{ref}", decisions=dec)
            reg = {"decisions": dec}
        dec = reg["decisions"]
        if sum(dec.values()):
            card["decisions"] = dec
            card["s1_decided"] = round(dec["model"] / sum(dec.values()), 4)
    return card


def _registry_path(cfg) -> Path:
    return Path(cfg.work_dir) / "jobs.json"


def _registry(cfg) -> dict:
    """{job name: {"queue", "live" (once finished), "cw": {kind: progress} (once finished)}} on this machine."""
    try:
        return json.loads(_registry_path(cfg).read_text())
    except (OSError, ValueError):
        return {}


def _registry_put(cfg, name: str, **fields) -> None:
    reg = _registry(cfg)
    reg.setdefault(name, {}).update(fields)
    path = _registry_path(cfg)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(reg, indent=1))
    tmp.replace(path)


def _job_live(cfg, name: str | None, queues: list[str]) -> dict:
    """A submitted training job's live status: the AWS Batch service job and the SageMaker training job it started
    ({} when not found). The job is looked up on the queue it was submitted to (the local registry), else on the
    given queues and then every queue of the loop; a finished job's state comes from the registry."""
    if not name:
        return {}
    known = _registry(cfg).get(name) or {}
    if (known.get("live") or {}).get("batch") in _TERMINAL:
        return known["live"]
    queues = list(dict.fromkeys(([known["queue"]] if known.get("queue") else []) + [q for q in queues if q] + ALL_QUEUES))
    try:
        import boto3

        sess = boto3.Session(profile_name=cfg.get("aws_profile") or "sagemaker", region_name=cfg.region)
        b, sm = sess.client("batch"), sess.client("sagemaker")
        for q in queues:
            jobs = b.list_service_jobs(jobQueue=q, filters=[{"name": "JOB_NAME", "values": [name]}]).get("jobSummaryList", [])
            if not jobs:
                continue
            j = sorted(jobs, key=lambda x: x.get("createdAt", 0))[-1]
            d = b.describe_service_job(jobId=j["jobId"])
            out = {"queue": q, "batch": d.get("status"), "batch_reason": d.get("statusReason"), "batch_id": j["jobId"],
                   "priority": d.get("schedulingPriority"),
                   "submitted": datetime.fromtimestamp(d["createdAt"] / 1000).strftime("%Y-%m-%d %H:%M") if d.get("createdAt") else None}
            arn = ((d.get("latestAttempt") or {}).get("serviceResourceId") or {}).get("value", "")
            if arn:
                tj = sm.describe_training_job(TrainingJobName=arn.rsplit("/", 1)[-1])
                start, end = tj.get("TrainingStartTime"), tj.get("TrainingEndTime")
                el = ((end or datetime.now(start.tzinfo)) - start).total_seconds() / 3600 if start else None
                out.update(sagemaker_job=tj["TrainingJobName"], sagemaker=tj["TrainingJobStatus"],
                           secondary=tj.get("SecondaryStatus"), failure=tj.get("FailureReason"),
                           started=start.strftime("%Y-%m-%d %H:%M") if start else None,
                           ended=end.strftime("%Y-%m-%d %H:%M") if end else None,
                           hours=round(el, 2) if el is not None else None,
                           instances=f"{tj['ResourceConfig']['InstanceCount']} x {tj['ResourceConfig']['InstanceType']}",
                           max_run_h=round(tj.get("StoppingCondition", {}).get("MaxRuntimeInSeconds", 0) / 3600, 1),
                           history=[f"{h['StartTime'].strftime('%H:%M')} {h['Status']}" for h in tj.get("SecondaryStatusTransitions", [])][-6:])
            done = out.get("batch") in _TERMINAL and (not arn or out.get("sagemaker") in ("Completed", "Failed", "Stopped"))
            _registry_put(cfg, name, queue=q, **({"live": out} if done else {}))
            return out
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {str(exc)[:160]}"}
    return {"batch": "not found on " + ", ".join(queues)}


def _cw_progress(cfg, sm_job: str | None, kind: str, job_name: str | None = None) -> dict:
    """{"step", "loss", "sec_per_step", "points": [[step, loss], ...]} from the training job's CloudWatch log ({} if none).
    A finished job's (``job_name`` in the registry with a final state) is read once and then kept in the registry."""
    if not sm_job:
        return {}
    known = _registry(cfg).get(job_name or "") or {}
    if (known.get("cw") or {}).get(kind) and (known.get("live") or {}).get("batch") in _TERMINAL:
        return known["cw"][kind]
    out = _cw_read(cfg, sm_job, kind)
    if job_name and out.get("points") and (known.get("live") or {}).get("batch") in _TERMINAL:
        _registry_put(cfg, job_name, cw={**(known.get("cw") or {}), kind: out})
    return out


def _cw_read(cfg, sm_job: str, kind: str) -> dict:
    import re

    try:
        import boto3

        logs = boto3.Session(profile_name=cfg.get("aws_profile") or "sagemaker", region_name=cfg.region).client("logs")
        group = "/aws/sagemaker/TrainingJobs"
        streams = logs.describe_log_streams(logGroupName=group, logStreamNamePrefix=sm_job + "/algo-1").get("logStreams", [])
        if not streams:
            return {}
        stream = streams[0]["logStreamName"]
        pat = "Step" if kind == "s1" else "global_step"
        pts, acc, last, sps, token = [], [], None, None, None
        for _ in range(40):  # up to ~40 pages of matching lines
            kw = {"logGroupName": group, "logStreamNames": [stream], "filterPattern": f'"{pat}"', "limit": 10000}
            if token:
                kw["nextToken"] = token
            r = logs.filter_log_events(**kw)
            for e in r.get("events", []):
                m = (re.search(r"Step (\d+): .*?\bloss=([\d.eE+-]+)(?:.*?t/step_s=([\d.]+))?", e["message"]) if kind == "s1" else
                     re.search(r"'loss': '([\d.eE+-]+)'.*?'global_step/max_steps': '(\d+)/\d+'", e["message"]))
                if not m:
                    continue
                if kind == "s1":
                    step, loss = int(m.group(1)), float(m.group(2))
                    if m.group(3):
                        sps = float(m.group(3))
                else:
                    loss, step = float(m.group(1)), int(m.group(2))
                    t = re.search(r"'train_speed\(s/it\)': '([\d.]+)'", e["message"])
                    if t:
                        sps = float(t.group(1))
                    a = re.search(r"'token_acc': '([\d.]+)'", e["message"])
                    if a:
                        acc.append([step, round(float(a.group(1)), 4)])
                pts.append([step, round(loss, 5)])
                last = (step, loss)
            token = r.get("nextToken")
            if not token:
                break
        if not pts:
            return {}
        pts = sorted({p[0]: p for p in pts}.values())
        k = max(1, len(pts) // 200)
        acc = sorted({p[0]: p for p in acc}.values())
        ka = max(1, len(acc) // 200)
        return {"step": last[0], "loss": last[1], "sec_per_step": sps, "points": pts[::k] + ([pts[-1]] if pts[-1] not in pts[::k] else []),
                "acc": (acc[::ka] + ([acc[-1]] if acc[-1] not in acc[::ka] else [])) if acc else []}
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {str(exc)[:120]}"}


def _s2_tracked(cfg, card: dict, job: dict | None, now_running: list, k) -> dict:
    """A System2 card with its tracked SageMaker job (name / queues / steps from the config): status, loss, ETA."""
    if not job or not job.get("name"):
        return card
    live = _job_live(cfg, job.get("name"), job.get("queues") or ["fss-vla-p5-48xlarge-us-west-2"])
    cw = _cw_progress(cfg, live.get("sagemaker_job"), "s2", job.get("name"))
    if job.get("steps"):
        card["steps"] = int(job["steps"])
    if cw.get("points"):
        card.update(loss=cw["points"], step=cw["step"], sec_per_step=cw.get("sec_per_step"), token_acc=cw.get("acc") or [])
        if card.get("steps") and cw.get("sec_per_step"):
            card.update(_eta((card["steps"] - cw["step"]) * cw["sec_per_step"] / 3600))
    card.update(status=_live_status(live, "queued"), job=job.get("name"), live=live,
                job_state=(f"{live.get('batch')} (Batch) / {live.get('sagemaker')} - {live.get('secondary')} (SageMaker)"
                           if live.get("sagemaker") else live.get("batch")))
    if job.get("note"):
        card["note"] = job["note"]
    if card["status"] == "running":
        now_running.append({"k": k, "stage": "s2_train", "progress": (card.get("step") or 0) / (card.get("steps") or 1),
                            "eta": card.get("eta") or ""})
    return card


def _live_status(job: dict, fallback: str) -> str:
    """The card's status from the live job: running only while SageMaker trains; waiting while queued or starting."""
    if not job or job.get("error"):
        return fallback
    sm, b = job.get("sagemaker"), job.get("batch")
    if sm == "Completed" or b == "SUCCEEDED":
        return "done"
    if sm in ("Failed", "Stopped") or b == "FAILED":
        return "failed"
    if sm == "InProgress" and job.get("secondary") == "Training":
        return "running"
    if b in ("SUBMITTED", "PENDING", "RUNNABLE", "SCHEDULED", "STARTING", "RUNNING") or sm == "InProgress":
        return "waiting"
    return fallback


def _size_gb(uri: str) -> float:
    from selfimprove import s3

    try:
        return round(sum(n for _, n in s3.iter_keys(uri.rstrip("/") + "/")) / 1e9, 2)
    except Exception:  # noqa: BLE001
        return 0.0


def live_state(config: str) -> dict:
    import sys

    sys.path.insert(0, str(ROOT))
    from selfimprove import s3
    from selfimprove import tasks as T
    from selfimprove.config import Config
    from selfimprove.data.stage import s2_uri
    from selfimprove.train import launch

    cfg = Config.load(config, [])
    s3.configure(cfg.get("aws_profile"), cfg.region)
    st = s3.read_json(f"{cfg.exp_uri}/state.json", default=None) or {}
    sit = st.get("iterations") or {}
    r = cfg["rollout"] or {}
    plan0 = T.plan_round(cfg, 0, {})
    tasks = sorted({e.task for e in plan0})
    sets = {row["task"]: row.get("task_set") for row in T.rollout_tasks()}
    n_target = sum(sets.get(t) in ("atomic_seen", "composite_seen") for t in tasks)
    t = cfg["train"]
    iters, trends = [], {"iterations": [], "rollout_success": [], "s1_step_share": [], "eval_success": [],
                         "eval_s1s2h_success": [], "eval_s1base_s2k_success": [], "eval_s1k_s2base_success": [], "eval_s1k_s2old_success": [], "s1_decided_s1s2": [], "s1_decided_s1s2h": [],
                         "api_cost_usd": []}
    now_running = []
    for k in range(max(cfg.iterations, SHOW_ROUNDS)):
        if k >= cfg.iterations:  # a placeholder: rounds beyond the configured ones (raise iterations to run them)
            iters.append({"k": k, "label": f"round {k} (not configured)", "placeholder": True,
                          **{st: {"status": "queued"} for st in ("rollout", "preprocess", "s1_train", "s2_train",
                                                                  "eval_s1s2", "eval_s1s2h")}})
            for key in trends:
                trends[key].append(f"round {k}" if key == "iterations" else None)
            continue
        sk = sit.get(str(k)) or sit.get(k) or {}
        ro_s, pp_s, tr_s, ev_s = (sk.get(x) or {} for x in ("rollout", "preprocess", "train", "eval"))
        it_uri = f"{cfg.exp_uri}/iter_{k:02d}"
        plan = s3.read_json(f"{cfg.rollout_uri(k)}/_plan.json", default=None) or {}
        done = s3.read_json(f"{cfg.rollout_uri(k)}/_DONE", default=None)
        prog = done or s3.read_json(f"{cfg.rollout_uri(k)}/_status.json", default=None) or {}
        planned = int(prog.get("episodes_planned") or len(plan.get("episodes") or []) or len(plan0))
        eps = plan.get("episodes") or []
        pert = sum(e.get("start_salt") is not None for e in eps)
        ro_status = "done" if done else MAP.get(ro_s.get("status", "pending"), "queued")
        if ro_status == "queued" and (k == 0 or (sit.get(str(k - 1)) or {}).get("train", {}).get("status") == "done"):
            ro_status = "waiting"
        ckpt = plan.get("s1_ckpt") or ro_s.get("ckpt") or (cfg["start"]["s1_ckpt"] if k == 0 else None)
        rollout = {"status": ro_status, "s1_ckpt": "start (270k)" if k == 0 else f"round {k - 1}", "s1_ckpt_uri": ckpt,
                   "planned": planned, "episodes": prog.get("episodes_done"),
                   "failed": prog.get("episodes_failed"), "success": prog.get("success_rate"),
                   "by_set": {"atomic": prog.get("success_rate_atomic"), "composite": prog.get("success_rate_composite")}
                   if prog.get("success_rate") is not None else None,
                   "s1_step_share": prog.get("s1_step_share"), "turns_mean": prog.get("turns_mean"),
                   "episode_minutes": prog.get("episode_minutes_mean"), "prompt_tokens_mean": prog.get("tokens_prompt_mean"),
                   "cached_frac": prog.get("tokens_cached_frac"), "nodes": prog.get("nodes"), "hours": prog.get("elapsed_h"),
                   "api_cost_usd": prog.get("api_cost_usd"), "tokens_in": prog.get("tokens_input_total"),
                   "tokens_in_cached": prog.get("tokens_input_cached_total"), "tokens_out": prog.get("tokens_output_total"),
                   "started": ro_s.get("started"), "finished": ro_s.get("finished"),
                   "perturb": (f"{pert}/{len(eps)} perturbed (+-{r.get('start_shift', 0) * 100:.0f} cm, "
                               f"+-{r.get('start_turn', 0):g} deg)" if eps else None),
                   "uri": f"{cfg.rollout_uri(k)}/", "local": str(cfg.work_dir / f"iter_{k:02d}" / "rollout")}
        sites_f = ROOT / "site" / "rounds" / f"{cfg.exp_id}_iter_{k:02d}.json"
        sites = json.loads(sites_f.read_text()) if sites_f.exists() else {}
        if sites.get("rollout_site"):
            rollout["site"] = "../" + sites["rollout_site"]
        else:  # being built: the pages written so far (the server lists the folder until its index.html exists)
            sdir = ROOT / "site" / f"debug_{cfg.exp_id}_iter_{k:02d}"
            if sdir.exists():
                n_pages = sum(1 for _ in sdir.glob("*.html"))
                done_idx = (sdir / "index.html").exists()
                rollout["site"] = f"../debug_{cfg.exp_id}_iter_{k:02d}/" + ("index.html" if done_idx else "")
                if not done_idx:
                    rollout["site_label"] = (f"round {k}'s rollout site, being built: {n_pages:,} / {planned:,} episode pages "
                                             f"so far (opens the pages built so far; the index comes at the end)")
        if ro_status == "running" and planned:
            rate = float(prog.get("episodes_per_hour") or 0)
            left = planned - int(prog.get("episodes_done") or 0)
            rollout.update(_eta(left / rate if rate > 0 else None))
            now_running.append({"k": k, "stage": "rollout", "progress": (prog.get("episodes_done") or 0) / planned,
                                "eta": rollout.get("eta", "")})
        s1m = s3.read_json(f"{cfg.s1_shard_uri(k)}/meta.json", default=None)
        s2m = s3.read_json(f"{s2_uri(cfg, k)}/meta.json", default=None)
        pp_status = "done" if s1m else MAP.get(pp_s.get("status", "pending"), "queued")
        pp_eta = {}
        if pp_status == "running" and pp_s.get("started"):
            try:
                gone = (datetime.now() - datetime.strptime(pp_s["started"], "%Y-%m-%d %H:%M:%S")).total_seconds() / 3600
                pp_eta = _eta(max(0.05, PREPROCESS_HOURS - gone))
            except ValueError:
                pp_eta = {}
        if pp_status == "running":
            now_running.append({"k": k, "stage": "preprocess", "progress": 0.5, "eta": pp_eta.get("eta", "")})
        pre = {"status": pp_status, "started": pp_s.get("started"), "finished": pp_s.get("finished"), **pp_eta}
        if sites.get("data_site"):
            insp, view = sites.get("inspector", "http://127.0.0.1:7891"), sites.get("view")
            pre["site"] = "../" + sites["data_site"]
            pre["inspect_s1"] = f"{insp}/system1_training_sample?dataset={view}"
            pre["inspect_s2"] = f"{insp}/system2_training_sample?dataset={view}"
        elif pp_status == "done":
            pre["site_note"] = "the round's data site is being built (scripts/build_round_sites.py)"
        if s1m:
            use = s1m.get("segment_use") or {}
            pre["s1"] = {"spans": sum(v for a, v in use.items() if a.endswith("/kept")), "samples": s1m.get("samples"),
                         "shards": s1m.get("shards"), "size_gb": _size_gb(f"{cfg.s1_shard_uri(k)}/shards"),
                         "episodes_used": s1m.get("episodes_used"), "episodes": s1m.get("episodes"),
                         "recovery_spans": use.get("recovery/kept"), "kept": use,
                         "seconds": s1m.get("seconds"), "uri": f"{cfg.s1_shard_uri(k)}/",
                         "local": str(cfg.work_dir / f"iter_{k:02d}" / "s1_training_shard")}
        if s2m:
            dec = s2m.get("per_decision") or {}
            pre["s2"] = {"rows": s2m.get("num_samples"), "shards": s2m.get("num_shards"),
                         "decisions": {"model": dec.get("s1", 0), "expert": dec.get("harness", 0)},
                         "closing": (s2m.get("per_kind") or {}).get("closing"), "kinds": s2m.get("per_kind"),
                         "judges": s2m.get("per_judge"), "size_gb": _size_gb(f"{s2_uri(cfg, k)}/shards"),
                         "built": str(s2m.get("built") or "").replace("T", " ")[:16],
                         "uri": f"{s2_uri(cfg, k)}/", "local": str(cfg.work_dir / f"iter_{k:02d}" / "s2_training_shard")}
        job = tr_s.get("job") or {}
        tr_status = MAP.get(tr_s.get("status", "pending"), "queued")
        live = _job_live(cfg, (tr_s.get("launch") or {}).get("job_name"),   # the queue it was submitted to first
                         [(tr_s.get("launch") or {}).get("queue"), t.get("queue_full_name")]) if tr_status in ("running", "done", "failed") else {}
        if tr_status != "done":
            tr_status = _live_status(live, tr_status)
        ckpts = launch.find_checkpoints(cfg, k) if tr_status in ("running", "done") else []
        loss = _wandb_loss(cfg, k) if tr_status in ("running", "done") else []
        cw = (_cw_progress(cfg, live.get("sagemaker_job"), "s1", (tr_s.get("launch") or {}).get("job_name"))
              if tr_status in ("running", "done", "failed") else {})
        if not loss and cw.get("points"):
            loss = cw["points"]
        steps = int(t["steps"])
        s1_train = {"status": tr_status, "job": (tr_s.get("launch") or {}).get("job_name") or job.get("training_job"),
                    "instances": f"{t.get('instance_count', 2)} x {t.get('instance_type', 'p5')}",
                    "from_ckpt": rollout["s1_ckpt"], "batch": t["batch_size"], "steps": steps,
                    "step": loss[-1][0] if loss else (steps if tr_status == "done" else None),
                    "sec_per_step": cw.get("sec_per_step"),
                    "eta": "",
                    "lr": f"{t.get('lr')} flat, EMA {t.get('ema_decay')}", "new_frac": t.get("new_data_fraction"),
                    "data": (f"{pre['s1']['samples']:,} rollout samples ({float(t.get('new_data_fraction', 0.8)):.0%} of "
                             f"each batch) + the base set" if pre.get("s1") else None),
                    "started": job.get("start") or tr_s.get("submitted"),
                    # the queue the job ran on (round 0 / 1: the reserved VLA queue; round 2 on: VLA spot), not today's config
                    "queue": (f"{live['queue']} (priority {live.get('priority')})" if live.get("queue") else
                              f"{t.get('queue_full_name') or t.get('queue')} (priority {t.get('queue_priority')})"),
                    "job_state": (f"{live.get('batch')} (Batch) / {live.get('sagemaker')} - {live.get('secondary')} (SageMaker)"
                                  if live.get("sagemaker") else (live.get("batch") or job.get("secondary") or job.get("batch_status"))),
                    "live": live,
                    "loss": loss, "ckpts": [{"step": a, "uri": b} for a, b in ckpts], "ckpt_uri": f"{cfg.s1_ckpt_uri(k)}/"}
        if loss and cw.get("sec_per_step") and tr_status == "running":
            s1_train.update(_eta((steps - loss[-1][0]) * cw["sec_per_step"] / 3600))
        if tr_status == "running":
            now_running.append({"k": k, "stage": "s1_train", "progress": (loss[-1][0] / steps) if loss else 0.0,
                                "eta": s1_train.get("eta") or job.get("secondary") or ""})
        s2r = (cfg.get("s2") or {}).get("round") or {}
        rows = (pre.get("s2") or {}).get("rows")
        frac, ep = float(s2r.get("new_fraction", 0.8)), int(s2r.get("epochs", 3))
        s2_train = {"status": "queued", "model": "Qwen3-VL-4B, full fine-tune",
                    "from_ckpt": "the System2 base (start column)" if k == 0 else f"round {k - 1}'s System2",
                    "rounds": f"{k}", "rows": rows,
                    "data": ((f"{num(rows)} samples of round {k}: iter_{k:02d}/s2_training_shard, built "
                              f"{(pre.get('s2') or {}).get('built') or '?'} ({frac:.0%} of each batch) + "
                              f"{(cfg.get('s2') or {}).get('base', {}).get('data_name', 'the old set')} ({1 - frac:.0%})") if rows
                             else f"the round's S2 training shards ({frac:.0%}) + "
                                  f"{(cfg.get('s2') or {}).get('base', {}).get('data_name', 'the old set')} ({1 - frac:.0%})"),
                    "data_uri": f"{s2_uri(cfg, k)}/", "base_data_uri": (cfg.get("s2") or {}).get("base", {}).get("data_uri"),
                    "epochs": f"{ep} over the round's samples", "batch": int(s2r.get("batch", 192)), "lr": s2r.get("lr", "1e-5"),
                    "steps": math.ceil(ep * int(rows) / (frac * int(s2r.get("batch", 192)))) if rows else None,
                    "ckpt_uri": f"{it_uri}/s2_ckpts/", "note": "optional: only the evaluation needs it"}
        if pre.get("inspect_s2"):
            s2_train["inspect"] = {"href": pre["inspect_s2"], "label": f"round {k}'s S2 training samples in the inspector"}
        # the round's S2 job: the launch record of selfimprove/train/s2_rounds.py (iter_k/s2_ckpts/_launch.json)
        s2_rec = s3.read_json(f"{it_uri}/s2_ckpts/_launch.json", default=None) or {}
        s2_job = (((cfg.get("dashboard") or {}).get("jobs") or {}).get(k) or {}).get("s2_train")
        if s2_rec.get("job_name"):
            s2_job = {"name": s2_rec["job_name"], "queues": [s2_rec.get("queue")], "steps": s2_rec.get("steps")}
            s2_train.update(from_ckpt=s2_rec.get("init"), ckpt_uri=s2_rec.get("checkpoint_uri"),
                            note=f"submitted {s2_rec.get('submitted')} by selfimprove.train.s2_rounds "
                                 f"({num(s2_rec.get('samples'))} samples x {s2_rec.get('epochs')} epochs / "
                                 f"({s2_rec.get('new_fraction')} x 192) = {num(s2_rec.get('steps'))} steps)")
        s2_train = _s2_tracked(cfg, s2_train, s2_job, now_running, k)
        ho = (cfg.get("dashboard") or {}).get("heldout") or {}
        ev = _heldout(cfg, (ho.get("s1s2") or {}).get(k), f"System1 round {k} + System2 round {k}")
        evh = _heldout(cfg, (ho.get("s1s2h") or {}).get(k), f"System1 round {k} + System2 round {k} + Astra takeovers")
        # the frozen pairings (which part of a change is S1's, which S2's): one lane each
        diag = {f"eval_{key}": _heldout(cfg, (ho.get(key) or {}).get(k), lab)
                for key, lab in DIAG_LANES(k)}
        for key2, card in (("eval_s1s2", ev), ("eval_s1s2h", evh), *diag.items()):
            if card["status"] == "running" and card.get("units"):
                now_running.append({"k": k, "stage": key2, "progress": (card.get("episodes") or 0) / card["units"], "eta": ""})
        extra = ((cfg.get("dashboard") or {}).get("links") or {}).get(k) or ((cfg.get("dashboard") or {}).get("links") or {}).get(str(k)) or {}
        for stage, d in (("rollout", rollout), ("preprocess", pre), ("s1_train", s1_train)):
            if extra.get(stage):
                d["extra_links"] = extra[stage]
        label = f"round {k}"
        iters.append({"k": k, "label": label, "rollout": rollout, "preprocess": pre, "s1_train": s1_train,
                      "s2_train": s2_train, "eval_s1s2": ev, "eval_s1s2h": evh, **diag})
        trends["iterations"].append(f"round {k}")
        trends["rollout_success"].append(prog.get("success_rate"))
        trends["s1_step_share"].append(prog.get("s1_step_share"))
        trends["eval_success"].append(_done_rate(ev))
        trends["eval_s1s2h_success"].append(_done_rate(evh))
        for key2, card in diag.items():
            trends.setdefault(f"{key2}_success", []).append(_done_rate(card))
        trends["s1_decided_s1s2"].append(ev.get("s1_decided"))
        trends["s1_decided_s1s2h"].append(evh.get("s1_decided"))
        trends["api_cost_usd"].append(prog.get("api_cost_usd"))
    sb = (cfg.get("s2") or {}).get("base") or {}
    start_s2 = {"status": "queued", "model": "Qwen3-VL-4B, full fine-tune", "from_ckpt": "the original Qwen3-VL-4B-Instruct",
                "data": (f"the old set only: {sb.get('data_name', 'full0804')} ({num(sb.get('samples'))} samples; the new format, "
                         "the ongoing milestone view of 2026-11-26)"),
                "epochs": sb.get("epochs", 2), "batch": int(sb.get("batch", 192)), "lr": sb.get("lr", "1e-5"),
                "steps": sb.get("steps"), "instances": sb.get("instances"), "queue": sb.get("queue"),
                "ckpt_uri": sb.get("ckpt_uri"), "data_uri": sb.get("data_uri"),
                "note": sb.get("note", "every round's System2 continues from here (round 0 from this one)")}
    if sb.get("inspector_view"):
        start_s2["inspect"] = {"href": f"http://127.0.0.1:7891/system2_training_sample?dataset={sb['inspector_view']}",
                               "label": f"the old set ({sb.get('data_name')}) in the inspector"}
    start_s2 = _s2_tracked(cfg, start_s2, ((cfg.get("dashboard") or {}).get("start") or {}).get("s2_train"), now_running, "start")
    _durations(start_s2)
    for it in iters:
        for key in ("rollout", "preprocess", "s1_train", "s2_train", "eval_s1s2", "eval_s1s2h",
                    *(f"eval_{x}" for x, _ in DIAG_LANES(0))):
            _durations(it.get(key) or {})
    ho = (cfg.get("dashboard") or {}).get("heldout") or {}
    start_eval = _heldout(cfg, (ho.get("s1s2") or {}).get("start"), "S1 base (270k) + S2 base")
    if start_eval["status"] == "running" and start_eval.get("units"):
        now_running.append({"k": "start", "stage": "eval_s1s2",
                            "progress": (start_eval.get("episodes") or 0) / start_eval["units"], "eta": ""})
    refs = [{**_heldout(cfg, x.get("run"), x.get("label") or x.get("run")), "label": x.get("label") or x.get("run")}
            for x in (ho.get("reference") or [])]
    start = {"k": "start", "label": "start",
             "s1": {"status": "done", "ckpt": cfg["start"]["s1_ckpt"], "note": "S1 base: the 270k openpi checkpoint (round 0's rollout System1)"},
             "s2_train": start_s2, "eval_s1s2": start_eval,
             "eval_s1k_s2base": {**start_eval, "label": "S1 base + S2 base"},
             "eval_s1base_s2k": {**start_eval, "label": "S1 base + S2 base"},
             "eval_s1k_s2old": {**_heldout(cfg, (ho.get("s1k_s2old") or {}).get("start"), "S1 base + the old 0804 S2")}}
    nxt = next((f"{it['label']}: {s}" for it in iters for s in ("rollout", "preprocess", "s1_train")
                if it[s]["status"] in ("waiting", "queued")), "all rounds done")
    base = cfg["eval"].get("baseline") or {}
    return {"exp": cfg.exp_id, "mock": False, "updated": time_now(), "heartbeat": st.get("heartbeat"),
            "title": "Self-improvement loop",
            "subtitle": f"{len(tasks)} development tasks ({n_target} target), {cfg.seeds_per_task(0)} recorded episodes per "
                        f"task per round, {cfg.iterations} rounds",
            "config": {"tasks": len(tasks), "target_tasks": n_target, "held_out": "16 composite_unseen (never trained)",
                       "episodes_per_round": len(plan0), "rounds": cfg.iterations,
                       "split": (f"{r.get('start_draw', 'fresh')} draw of the recorded starts; "
                                 + ("perturbed only when a recording is played again" if r.get("augment_from_round", 1) is None
                                    else f"perturbed from round {r.get('augment_from_round', 1)}")
                                 + f" (+-{r.get('start_shift', 0) * 100:.0f} cm, +-{r.get('start_turn', 0):g} deg)"),
                       "s1_start": cfg["start"]["s1_ckpt"],
                       "s2": ("Qwen3-VL-4B, single mode (judge, milestone, decision, subgoal), the ongoing milestone view: a base "
                              "trained on full0804_v4 only (2 epochs, LR 1e-5) at the start, then each round from the previous "
                              "round's, 80% the round's S2 training shards / 20% full0804_v4, 3 epochs, LR 5e-6"),
                       "train": f"batch {t['batch_size']}, {float(t.get('new_data_fraction', 0.8)):.0%} rollout / "
                                f"{1 - float(t.get('new_data_fraction', 0.8)):.0%} base, {int(t['steps']) // 1000}k steps, "
                                f"ckpts every {int(t['save_interval']) // 1000}k, {t.get('queue_full_name') or t.get('queue')}",
                       "exp_uri": f"{cfg.exp_uri}/", "local": str(cfg.work_dir),
                       "api_price": r.get("api_price")},
            "now": {"running": now_running, "next": nxt, "events": (st.get("events") or [])[-12:]},
            "monitor": _monitor(cfg),
            "baseline": {"label": base.get("label", "start: S1 base (270k) + the 0804 S2, language steering"), "success": base.get("overall"),
                         "by_set": {a: base[a] for a in ("atomic_seen", "composite_seen", "composite_unseen") if a in base},
                         "note": base.get("note", "the earlier target-split run, 1,500 episodes")},
            "trends": trends, "iterations": iters, "start": start, "heldout_reference": refs,
            "generated": time_now(), "s3": s3_layout(cfg),
            "reference": (cfg.get("dashboard") or {}).get("reference") or []}


def _monitor(cfg) -> dict:
    """The monitoring agent's heartbeat and its findings: one JSON object per line in <work_dir>/monitor.jsonl,
    {"t": "...", "kind": "heartbeat" | "finding", "level": "info" | "warn" | "error", "stage": ..., "text": ...}."""
    f = cfg.work_dir / "monitor.jsonl"
    if not f.exists():
        return {}
    rows = []
    for line in f.read_text().splitlines()[-500:]:
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    beats = [r for r in rows if r.get("kind") == "heartbeat"]
    finds = [r for r in rows if r.get("kind") == "finding"]
    return {"heartbeat": beats[-1] if beats else None, "findings": finds[-15:][::-1]}


def s3_layout(cfg) -> dict:
    """The experiment's S3 layout as a tree: {name, desc, by (writes -> reads), children}."""
    n = lambda name, desc="", by="", children=None: {"name": name, "desc": desc, "by": by, "children": children or []}  # noqa: E731
    episode = n("<task>/<recording>/", "one episode (e.g. AddSugarCubes/101/)", "rollout nodes -> preprocessing, rollout site", [
        n("result.json", "success, settings, tokens and cost inputs, the start shift"),
        n("rollout.json", "the node's summary: success, S1 share, turns, tokens, errors"),
        n("events.jsonl", "every turn's judge / subgoal / System1 run (the turns S1 and S2 data are cut from)"),
        n("cells.jsonl, transcript.json, prompt.md", "Astra's code cells, its conversation, the system prompt"),
        n("states.jsonl, chunk_scores.jsonl", "the robot state per step; System1's surrogate loss per chunk"),
        n("trajectory/", "every control step: cameras, state, action (steps_*.npz), scene.json, model.xml.gz"),
        n("cells/, frames/, pictures/", "the pictures Astra saw"),
    ])
    rnd = n("iter_NN/", "one round (round k = the rollout with System1 trained in round k-1)", "", [
        n("rollout/", "the round's rollout records", "rollout driver (Ray) -> preprocessing", [
            n("_plan.json", "the planned episodes: task, recording, start salt, the S1 checkpoint"),
            n("_status.json, _DONE", "progress / final summary: episodes done & failed, success, S1 share, tokens, API cost",
              "rollout driver -> scheduler, dashboard"),
            episode,
        ]),
        n("s1_training_shard/", "System1 training data", "preprocessing -> S1 training (the 80% new stream)", [
            n("shards/*.tar", "openpi webdataset: images, state, action chunk, prompt meta; 2,048 samples a shard"),
            n("meta.json, _DONE", "stats: spans kept / dropped and why, samples, shards"),
            n("manifest.jsonl, segments.jsonl, README.md", "per-shard counts, every span's verdict"),
        ]),
        n("s2_training_shard/", "System2 training data (the milestone view of 2026-11-26: the ongoing milestone, its last "
                                "step listed as ongoing)", "preprocessing -> the round's S2 training (80% of each batch)", [
            n("shards/*.tar", "system2-shards: <key>.json messages + <key>.videobin (the last step's clip) / .imagebin0"),
            n("meta.json, _DONE, manifest.jsonl, README.md", "stats: per kind, judge, decision; per-shard counts; built"),
        ]),
        n("s2_ckpts/", "the round's System2: continued from round k-1's (round 0: the base), 3 epochs, LR 5e-6, the final "
                       "checkpoint only", "S2 training (SageMaker) -> the next round's S2 training, eval"),
        n("s1_ckpts/", "the round's System1", "S1 training (SageMaker) -> next round's rollout, eval", [
            n("si-<exp>-iterNN/pi05_robocasa_system1/si-<exp>-iterNN__progact_granfine_verbsimp_noexec/24999/",
              "the final checkpoint: params/ (EMA weights), assets/ (norm stats)"),
            n("_FINAL", "which checkpoint the next round uses", "scheduler -> scheduler"),
            n("_artifacts/", "SageMaker's job output"),
        ]),
        n("eval/target/", "held-out evaluation of the round (S1 + S2, and S1 + S2 + harness): _status.json, summary.json, "
                          "_DONE, every episode", "eval driver (Ray) -> scheduler, dashboard"),
    ])
    exp = n(cfg.exp_uri + "/", f"everything of {cfg.exp_id}", "", [
        n("config.yaml", "the experiment's resolved config (written once)", "scheduler"),
        n("s2_base/", "the System2 base: Qwen3-VL-4B-Instruct trained on the old set only, 2 epochs, LR 1e-5, the final "
                      "checkpoint only", "S2 base training (SageMaker, once) -> round 0's S2 training"),
        n("state.json", "the loop's state: every round's stages, the training jobs, events, heartbeat",
          "scheduler (every tick) -> dashboard"),
        rnd,
    ])
    shared = n("shared, outside the experiment", "", "", [
        n(f"{cfg.s3_root}/s2_base/full0804_v4/", "the old System2 set in the new format and view (2026-11-26): all of the S2 "
                                                  "base's data, 20% of each batch of every round's S2", "convert_full0804.py (once) -> S2 training"),
        n(cfg["start"]["s1_ckpt"] + "/", "the start System1 (270k openpi checkpoint)", "-> round 0"),
        n("s3://tri-ml-datasets-uw2/yinpeidai/system2_ckpt/qwen_released_ckpt/Qwen3-VL-4B-Instruct/",
          "the original Qwen3-VL-4B-Instruct: every S2 training starts from it", "-> S2 training"),
        n(f"{cfg.s3_root}/models/, _bundle/, sim_states/", "SAM3 weights, the node bundle, the recorded episodes' start states",
          "setup -> rollout nodes"),
    ])
    return {"root": cfg.exp_uri, "trees": [exp, shared],
            "note": f"Locally ({cfg.work_dir}): at most 3 rounds of raw rollouts, 8 S1 / 4 S2 shards per round for checking, "
                    "every round's website."}


def _eta(hours_left: float | None) -> dict:
    """{"eta": "YYYY-MM-DD HH:MM (x.x h left)", "eta_short": "HH:MM" or "HH:MM +1d"} for a stage with hours_left to go."""
    if hours_left is None or hours_left < 0:
        return {}
    t = datetime.now() + timedelta(hours=hours_left)
    days = (t.date() - datetime.now().date()).days
    rough = (f"~{round(hours_left * 60 / 5) * 5 or 5} min" if hours_left < 1 else
             f"~{hours_left:.1f} h" if hours_left < 10 else f"~{hours_left:.0f} h")
    return {"eta": t.strftime("%Y-%m-%d %H:%M") + (f" +{days}d" if days > 0 else "") + f" ({hours_left:.1f} h left)",
            "eta_short": rough}


#: preprocessing of a round took ~1.9 h (round 0: download 34 min, S1 shards 25, upload 25, S2 26): its ETA from the start
PREPROCESS_HOURS = 1.9


def num(v) -> str:
    return "?" if v is None else f"{int(v):,}"


def _t(x) -> datetime | None:
    try:
        return datetime.fromisoformat(str(x)[:19]) if x else None
    except ValueError:
        return None


def _h(hours: float) -> str:
    return f"{hours * 60:.0f} min" if hours < 1 else f"{hours:.1f} h"


def _durations(card: dict) -> None:
    """``took`` (a finished block's real time: rollout/preprocess from its start to its end, a training job from
    SageMaker's start to end) with ``took_detail``; ``queued_for`` (a submitted job not started yet: now - submitted)."""
    if not card:
        return
    live = card.get("live") or {}
    sub, start, end = _t(live.get("submitted")), _t(live.get("started")), _t(live.get("ended"))
    if card.get("status") == "done":
        if start and end:
            card["took"] = _h((end - start).total_seconds() / 3600)
            card["took_detail"] = f"trained {live.get('started')} -> {live.get('ended')}" + (
                f"; queued {_h((start - sub).total_seconds() / 3600)} before ({live.get('submitted')})" if sub else "")
        elif _t(card.get("started")) and _t(card.get("finished")):
            a, b = _t(card["started"]), _t(card["finished"])
            card["took"] = _h((b - a).total_seconds() / 3600)
            card["took_detail"] = f"{card['started'][:16]} -> {card['finished'][:16]}"
    elif sub and not start and card.get("status") in ("waiting", "queued"):
        card["queued_for"] = _h((datetime.now() - sub).total_seconds() / 3600)
        card["queued_detail"] = (f"in the queue since {live.get('submitted')} (AWS Batch {live.get('batch')}, priority "
                                 f"{live.get('priority')} on {live.get('queue')})")


def time_now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="si_sub50")
    ap.add_argument("--mock", action="store_true", help="placeholder numbers")
    ap.add_argument("--config", help="live: the experiment's config (state from S3, W&B)")
    ap.add_argument("--out", type=Path, default=ROOT / "site" / "dashboard")
    ap.add_argument("--every", type=int, default=0, help="live: rebuild every N seconds (0: once)")
    args = ap.parse_args()
    if not args.mock and not args.config:
        ap.error("--config CONFIG (live) or --mock")
    while True:
        try:
            state = mock_state(args.exp) if args.mock else live_state(args.config)
            write(state, args.out)
        except Exception as exc:  # noqa: BLE001 - e.g. an expired AWS login: keep the last page, try again next time
            if not args.every:
                raise
            import traceback

            print(f"refresh failed ({type(exc).__name__}: {str(exc)[:200]}); the last page stays, next try in "
                  f"{args.every} s\n{traceback.format_exc()[-1500:]}", flush=True)
        if not args.every:
            return 0
        import time

        time.sleep(args.every)


def write(state: dict, out: Path) -> None:
    args = argparse.Namespace(out=out)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "state.json").write_text(json.dumps(state, indent=1))
    page = (ROOT / "scripts" / "dashboard_template.html").read_text()
    (args.out / "index.html").write_text(page.replace("/*STATE*/null", json.dumps(state)))
    print(f"{args.out / 'index.html'} ({'mock' if state['mock'] else 'live'}, {len(state['iterations'])} iterations)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
