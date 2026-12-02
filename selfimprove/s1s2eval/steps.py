"""System1's step length for a System2 subgoal, without an <estimated_step> (the new System2 does not predict one).

    .venv/bin/python -m selfimprove.s1s2eval.steps --segments <iter_k/s1_training_shard/segments.jsonl> [--out assets/s1_step_table.json]

The table: per step type (the subgoal's first word: reach, grasp, carry, ...) the median and the p90 of the KEPT S1
training spans' lengths. For a subgoal, System1 is conditioned on ``Estimated Length = estimated_length(median)`` (the
training grid: 50, 75, 100, ... nearest) and runs at most ``min(cap, max(2 x estimate, p90))`` steps (the old loop's
min(400, 2 x est), widened to the type's p90 for long-tailed types such as go / search). A type not in the table uses
the ``*`` row (all spans).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from collections import defaultdict
from pathlib import Path

TABLE = Path(__file__).resolve().parents[2] / "assets" / "s1_step_table.json"


def build(segments: list[Path]) -> dict:
    by: dict[str, list[int]] = defaultdict(list)
    for path in segments:
        for line in open(path):
            r = json.loads(line)
            if r.get("kept") and r.get("steps"):
                by[str(r.get("primitive") or "?")].append(int(r["steps"]))
                by["*"].append(int(r["steps"]))
    out = {}
    for prim, v in sorted(by.items(), key=lambda kv: -len(kv[1])):
        v = sorted(v)
        out[prim] = {"n": len(v), "median": float(statistics.median(v)), "p90": int(v[min(len(v) - 1, int(0.9 * len(v)))])}
    return {"source": [str(p) for p in segments], "types": out}


def load(path: Path = TABLE) -> dict:
    return json.loads(Path(path).read_text())["types"]


def for_subgoal(subgoal: str, table: dict, cap: int = 400) -> dict:
    """{"type", "est_length", "budget", "median", "p90"} for a subgoal."""
    from ..data.s1_select import primitive
    from ..data.trajectory import estimated_length

    prim = primitive(subgoal)
    row = table.get(prim) or table["*"]
    est = estimated_length(int(round(row["median"])))
    return {"type": prim if prim in table else f"{prim} (unknown: *)", "est_length": int(est),
            "budget": int(min(cap, max(2 * est, int(row["p90"])))), "median": row["median"], "p90": row["p90"]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--segments", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=TABLE)
    args = ap.parse_args(argv)
    t = build(args.segments)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(t, indent=1))
    for prim in list(t["types"])[:12]:
        print(prim, for_subgoal(prim + " x", t["types"]))
    print(f"{len(t['types'])} types -> {args.out}")
    return 0



# -- the other estimate source: what System1 base was trained with per subgoal (HexaShell's s1_est.json) ---------
HEXASHELL = Path(os.environ.get("SI_HEXASHELL_ROOT", "~/HexaShell-s1")).expanduser()
_S1EST: dict | None = None


def s1_est_options(subgoal: str) -> tuple[list[tuple[int, float]], str]:
    """HexaShell's ``S1.est_options``: the est_length values System1 base was trained with for this subgoal (most
    probable first) - as worded, else without 'continue to' / 'again', else by its first word, else 50."""
    import re

    global _S1EST
    if _S1EST is None:
        _S1EST = json.loads((HEXASHELL / "hexashell" / "benches" / "robocasa" / "s1_est.json").read_text())
    opts = _S1EST.get("options") or {}
    text = " ".join(str(subgoal or "").split()).strip().rstrip(".").lower()
    base = re.sub(r"\s+again$", "", re.sub(r"^continue to\s+", "", text))
    for key in (text, base):
        if key in opts:
            return [(int(v), float(p)) for v, p in opts[key]], "trained"
    verb = text.split(" ", 1)[0] if text else ""
    if verb in (_S1EST.get("verb_options") or {}):
        return [(int(v), float(p)) for v, p in _S1EST["verb_options"][verb]], "verb"
    return [(50, 1.0)], "default"


def for_subgoal_s1est(subgoal: str, cap: int = 400) -> dict:
    """{"type", "est_length", "budget", ...} from s1_est.json: the most probable trained estimate, the old loop's
    budget min(cap, 2 x estimate)."""
    opts, src = s1_est_options(subgoal)
    est = int(opts[0][0])
    return {"type": f"{(subgoal or '-').split(' ', 1)[0]} ({src})", "est_length": est, "budget": int(min(cap, 2 * est)),
            "median": None, "p90": None}


# -- per-task rules on top of the step table (assets/s1_est_overrides.json) ----------------------------------------
OVERRIDES = TABLE.parent / "s1_est_overrides.json"
_OVR: dict | None = None


def override(task: str | None, subgoal: str) -> int | None:
    """The rule's est_length for (task, step type), or None. The rules: the old System2's usual estimate for that
    step type on that task, only where the table's differed and the task lost to the old pipeline (seen tasks)."""
    global _OVR
    if _OVR is None:
        _OVR = json.loads(OVERRIDES.read_text()).get("tasks", {}) if OVERRIDES.exists() else {}
    if not task or task not in _OVR:
        return None
    from ..data.s1_select import primitive

    rule = _OVR[task].get(primitive(subgoal))
    return int(rule["est_length"]) if rule else None


def pick(subgoal: str, table: dict, source: str = "table", cap: int = 400, task: str | None = None) -> dict:
    """The estimate for a subgoal from ``source``: 'table' (the step table: per step type, with the per-task rules
    of ``s1_est_overrides.json`` when ``task`` is given) or 's1est' (per subgoal)."""
    if source == "s1est":
        return for_subgoal_s1est(subgoal, cap)
    out = for_subgoal(subgoal, table, cap)
    est = override(task, subgoal)
    if est is not None:
        out.update(est_length=est, budget=int(min(cap, max(2 * est, int(out["p90"])))), rule=f"{task}:{out['type']}")
    return out


if __name__ == "__main__":
    raise SystemExit(main())
