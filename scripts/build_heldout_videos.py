"""The held-out S1 + S2 episodes as videos, run by run (the start and each round), N episodes per task.

    AWS_PROFILE=sagemaker .venv/bin/python scripts/build_heldout_videos.py [--config configs/dev120.yaml]
        [--per-task 3] [--out site/heldout_videos] [--lanes s1s2]

For every run of the chosen lanes (dashboard.heldout in the config: ``s1s2`` = start, round 0..4) and every task,
the episodes' records come from S3 (episode.json + each turn's clip, the video System2 saw: every 5th control step,
4 fps, the 3 cameras tiled) and the turn clips are joined into one video per episode (ffmpeg concat, no re-encode).
The page: a task x run table (each cell: the episodes' outcomes); a cell opens the episode in every run side by
side, each video with its turns (System2's step, decision, P(expert), S1's estimate/steps/stop, the judge, the
thought), the playing turn highlighted. Episodes already downloaded are kept (re-run to fill runs still going).
"""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from selfimprove import s3  # noqa: E402
from selfimprove.config import Config  # noqa: E402

EVAL_ROOT = "s3://tri-ml-datasets-uw2/yinpeidai/self_improve/eval_s1s2"
LANES = {"s1s2": ("S1 {k} + S2 {k}", "S1 base + S2 base"), "s1k_s2base": ("S1 {k} + S2 base", "S1 base + S2 base"),
         "s1base_s2k": ("S1 base + S2 {k}", "S1 base + S2 base")}


def runs_of(cfg, lanes: list[str]) -> list[dict]:
    ho = (cfg.get("dashboard") or {}).get("heldout") or {}
    out, seen = [], set()
    for lane in lanes:
        fmt, start_label = LANES[lane]
        for k, ref in (ho.get(lane) or {}).items():
            if not ref or ref in seen or not str(ref).endswith("/new"):
                continue
            seen.add(ref)
            label = start_label if k == "start" else fmt.format(k=f"r{k}")
            out.append({"key": ref.replace("/", "__"), "ref": ref, "label": label, "lane": lane,
                        "order": -1 if k == "start" else int(k)})
    return sorted(out, key=lambda r: (list(LANES).index(r["lane"]), r["order"]))


def parsed(t: dict) -> dict:
    p = t.get("parsed")
    if isinstance(p, str):
        try:
            p = ast.literal_eval(p)
        except Exception:  # noqa: BLE001
            p = {}
    return p or {}


def fetch(run: dict, task: str, ep: int, media: Path) -> dict | None:
    flat = f"{task}__target__episode_{ep:06d}"
    d = media / run["key"] / flat
    doc_path = d / "episode.json"
    if not doc_path.exists():
        uri = f"{EVAL_ROOT}/{run['ref']}/{flat}"
        doc = s3.read_json(f"{uri}/episode.json", default=None)
        if not doc or "termination" not in doc:
            return None   # not finished yet
        for attempt in range(3):
            try:
                s3.sync_down(uri, d)
                break
            except Exception as exc:  # noqa: BLE001 - a flaky download: tried again, then left for the next run
                if attempt == 2:
                    print(f"skipped {run['ref']} {flat}: {exc}", flush=True)
                    return None
                time.sleep(5)
        doc_path.write_text(json.dumps(doc))   # the finished record (written last: its presence marks a complete copy)
    doc = json.loads(doc_path.read_text())
    clips = sorted(d.glob("turn*/clip.mp4"))
    video = d / "episode.mp4"
    if clips and not video.exists():
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as fh:
            for c in clips:
                fh.write(f"file '{c}'\n")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", fh.name, "-c", "copy",
                        str(video)], check=False)
        Path(fh.name).unlink(missing_ok=True)
    turns, t0, p_prev = [], 0.0, None
    for t in doc.get("turns") or []:   # a turn's decision came from the PREVIOUS reply: so did its P(expert)
        p = parsed(t)
        n_fr = int(t.get("clip_frames") or 0) if (d / f"turn{int(t.get('turn', 0)):02d}" / "clip.mp4").exists() else 0
        turns.append({"k": t.get("turn"), "subgoal": t.get("subgoal"), "milestone": t.get("milestone"),
                      "decision": t.get("decision"), "p": p_prev if t.get("decision") else None, "est": t.get("est_length"),
                      "budget": t.get("budget"), "steps": t.get("n_steps"), "stop": t.get("stop_reason"),
                      "judge": "success" if t.get("env_success") else p.get("judge"), "thought": p.get("thought"),
                      "rule": bool(t.get("interventions")) or bool(t.get("held_by_rule")), "t0": round(t0, 2),
                      "dur": round(n_fr / 4.0, 2)})
        t0 += n_fr / 4.0
        p_prev = t.get("p_expert")
    return {"success": bool(doc.get("episode_success")), "end": doc.get("termination"), "turns_n": doc.get("n_turns"),
            "steps": doc.get("n_env_steps"), "instruction": doc.get("instruction"),
            "video": f"media/{run['key']}/{flat}/episode.mp4" if video.exists() else None,
            "scene": f"media/{run['key']}/{flat}/turn00/scene.png" if (d / "turn00" / "scene.png").exists() else None,
            "turns": turns}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=str(ROOT / "configs" / "dev120.yaml"))
    ap.add_argument("--per-task", type=int, default=3, help="the first N held-out episodes of each task")
    ap.add_argument("--out", type=Path, default=ROOT / "site" / "heldout_videos")
    ap.add_argument("--lanes", default="s1s2", help="comma-separated: s1s2, s1k_s2base, s1base_s2k")
    args = ap.parse_args()
    cfg = Config.load(args.config, [])
    sys.path.insert(0, str(Path("~/HexaShell-s1").expanduser()))
    from hexashell.benches.robocasa import protocol as P

    tasks = [(t, s) for s in P.TARGET_SETS for t, _ in P.TASKS[s]]
    from selfimprove.eval import target as TG

    eps_of: dict[str, list[int]] = {}
    for u in TG.units():   # the held-out episodes (some tasks skip recordings: not always 0, 1, 2)
        eps_of.setdefault(u["task"], []).append(int(u["episode"]))
    eps_of = {t: sorted(v)[:args.per_task] for t, v in eps_of.items()}
    runs = runs_of(cfg, args.lanes.split(","))
    media = args.out / "media"
    data = {"runs": [{k: r[k] for k in ("key", "label", "ref", "lane")} for r in runs],
            "tasks": [{"task": t, "set": s, "episodes": eps_of.get(t, [])} for t, s in tasks], "per_task": args.per_task,
            "built": time.strftime("%F %H:%M"), "ep": {}}
    jobs = [(r, t, e) for r in runs for t, _ in tasks for e in eps_of.get(t, [])]
    with ThreadPoolExecutor(16) as pool:
        for (r, t, e), res in zip(jobs, pool.map(lambda j: fetch(*j, media), jobs)):
            if res is not None:
                data["ep"][f"{r['key']}|{t}|{e}"] = res
    tpl = (ROOT / "scripts" / "heldout_videos_template.html").read_text()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "index.html").write_text(tpl.replace("/*DATA*/null", json.dumps(data)))
    have = {r["key"]: sum(1 for k in data["ep"] if k.startswith(r["key"] + "|")) for r in runs}
    print(json.dumps({"out": str(args.out / "index.html"), "episodes": have}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
