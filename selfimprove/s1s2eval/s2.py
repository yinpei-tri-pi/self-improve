"""The self-improvement System2 at inference: the training prompt rebuilt turn by turn from its own replies.

The prompts are the training rows' (``selfimprove/s2/rows_v2.py``: ``SYSTEM``, ``user_first``, ``user_turn``,
``checklist_text``), so inference sees exactly what training saw:

- turn 0: the task and the opening scene (one 256x768 tiled image); the reply lists ``<milestones>``.
- turn k: the milestones (each done / ongoing / to do; the ongoing one with its recent steps, how each went, and last
  the step just executed, marked ongoing), "The last step was 'X', executed by the model/the expert", its video (the
  segment's frames every 5th control step, at most 32, 4 fps: ``rows_v2.clip_steps``), the gripper and the task status.

The view of turn k is built as training builds it: the milestone list is the latest ``<milestones>`` emitted so far;
the steps before the last one carry the verdict the NEXT reply gave them (``<judge>`` -> done / partial / failed); the
ongoing milestone is the last reply's ``<milestone>``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..s2 import rows_v2 as R

TAGS = ("thought", "judge", "milestones", "milestone", "decision", "subgoal")
JUDGES = ("task_begin", "subgoal_complete", "subgoal_incomplete", "subgoal_failed", "task_finish", "task_failed")
DECISION_BY = {"model": "s1", "expert": "agent"}  # the target's word -> who executes ("s1" / "agent", rows_v2.MOVER)


def parse(text: str) -> dict:
    """The reply's tags ({tag: str | None}) and ``ok`` (a judge, and a subgoal unless the judge closes the task)."""
    out = {}
    for t in TAGS:
        m = re.search(rf"<{t}>(.*?)</{t}>", text or "", re.S)
        out[t] = m.group(1).strip() if m else None
    if out["decision"] is not None:
        out["decision"] = out["decision"].lower()
    if out["judge"] and out["judge"] not in ("task_finish", "task_failed") and not out["subgoal"] and not out["milestone"]:
        # a closing reply under the wrong judge ("The task is complete." + subgoal_complete, nothing else): System2
        # says the task is done -> treated as task_finish (the final-milestone retry may still overrule it)
        out["judge_raw"], out["judge"] = out["judge"], "task_finish"
    closing = out["judge"] in ("task_finish", "task_failed")
    out["ok"] = bool(out["judge"]) and (closing or bool(out["subgoal"]))
    return out


@dataclass
class Turn:
    milestone: str
    subgoal: str
    by: str                      # who executed it: "s1" (the model) or "agent" (the expert)
    decision: str | None         # what System2 asked for ("model" / "expert"); may differ from ``by`` (S1+S2 mode)
    judge_of_this: str | None = None  # the verdict the next reply gave this step


@dataclass
class Conversation:
    goal: str
    turns: list[Turn] = field(default_factory=list)
    milestones: list[tuple[str, str]] = field(default_factory=list)

    def first_prompt(self) -> tuple[str, str]:
        return R.SYSTEM, R.user_first(self.goal)

    def turn_prompt(self, gripper: str, status: str = "ongoing") -> tuple[str, str]:
        """The prompt after the last step ran (``self.turns[-1]``)."""
        prev = self.turns[-1]
        done = [{"milestone": t.milestone, "subgoal": t.subgoal, "by": t.by,
                 "outcome": R.OUTCOME.get(t.judge_of_this, t.judge_of_this)} for t in self.turns[:-1]]
        view = R.checklist_text(done, prev.milestone, self.milestones, prev.subgoal)
        return R.SYSTEM, R.user_turn(self.goal, view, prev.subgoal, prev.by, gripper, status)

    @property
    def current_milestone(self) -> str:
        return self.turns[-1].milestone if self.turns else (self.milestones[0][1] if self.milestones else "")

    def observe(self, reply: dict) -> None:
        """A reply's judge closes the previous step; its milestones (if any) become the list."""
        if self.turns and reply.get("judge"):
            self.turns[-1].judge_of_this = reply["judge"]
        listed = R.parse_milestones(reply.get("milestones") or "")
        if listed:
            self.milestones = listed
        elif not self.milestones and reply.get("milestone"):
            self.milestones = R.parse_milestones(reply["milestone"])  # no list on the first turn: the one named

    def add_step(self, milestone: str | None, subgoal: str, by: str, decision: str | None) -> Turn:
        """The step about to run (System2's, or the one the rules put in its place)."""
        t = Turn(milestone=milestone or self.current_milestone, subgoal=subgoal, by=by, decision=decision)
        self.turns.append(t)
        return t


def clip_frame_indices(n_steps: int, start: int = 0) -> list[int]:
    """The frames of a segment of ``n_steps`` executed steps, starting at the episode's step ``start``, that System2
    sees: training's ``clip_steps(start, start + n - 1)`` (every 5th control step, at most 32, both ends) as indices
    into the segment's frames. ``start`` matters: clip_steps rounds absolute steps (half to even), so the same length
    at another start can pick a neighbouring frame."""
    return [t - start for t in R.clip_steps(start, start + max(0, n_steps - 1))]
