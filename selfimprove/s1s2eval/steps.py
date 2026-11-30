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


if __name__ == "__main__":
    raise SystemExit(main())
