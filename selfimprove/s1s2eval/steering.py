"""Language steering for the new System2: openpi's ``sys2_rules`` (unchanged) on the plan checklist the old System2
kept, rebuilt from the new System2's state.

The rules read the old checklist (``- [x] M1: ...`` / ``  * [~] M1.2: ...``), System2's subgoal and its estimated step.
The new System2 keeps the same information in another form (its milestone list, the steps of each milestone with
how they went, the step it gives next), so the checklist is rendered from it each turn:

- milestones before the ongoing one ``[x]``, the ongoing one ``[~]``, the later ones ``[ ]``;
- a milestone's steps as fine steps ``Mk.j`` (done ones ``[x]``; the subgoal about to run ``[~]``);
- the estimated step: the step table's estimate for the subgoal (``steps.for_subgoal``), which the rules may raise.

What the rules return is applied as the old loop applies it (combined_eval.py): the subgoal and estimate System1
runs, a skipped segment, a forced length, a stop, a re-query (logged; the new System2's prompt does not carry the
rules' plan, so re-asking would repeat the same greedy answer), a cancelled task_finish (the final-milestone retry),
held subgoals (``pending_resume``) and gripper pins (``action_overrides``). The rules' plan rewrites act within the
rule state only: System2 always sees its own milestone view.
"""

from __future__ import annotations

from .s2 import Conversation

_MID = __import__("re").compile(r"^(M\d+)\s*:\s*(.*)$")


def plan_text(conv: Conversation, milestone: str, subgoal: str | None) -> str:
    """The old checklist for the step about to run (``subgoal`` under ``milestone``; None: no step yet)."""
    order = [mid for mid, _ in conv.milestones]
    text = {mid: _MID.match(line).group(2) if _MID.match(line) else line for mid, line in conv.milestones}
    cur = (_MID.match(milestone or "") or _MID.match("M1: -")).group(1)
    if cur not in text:
        order.append(cur)
        text[cur] = (_MID.match(milestone).group(2) if _MID.match(milestone or "") else milestone) or cur
    steps: dict[str, list[tuple[str, str]]] = {m: [] for m in order}
    for t in conv.turns:
        m = (_MID.match(t.milestone or "") or _MID.match("M1: -")).group(1)
        steps.setdefault(m, []).append(("x", t.subgoal))
    if subgoal:
        steps.setdefault(cur, []).append(("~", subgoal))
    ci = order.index(cur)
    lines = []
    for i, m in enumerate(order):
        lines.append(f"- [{'x' if i < ci else '~' if i == ci else ' '}] {m}: {text.get(m, m)}")
        for j, (mark, s) in enumerate(steps.get(m, []), 1):
            lines.append(f"  * [{mark}] {m}.{j}: {s}")
    return "\n".join(lines)


class Steering:
    """The rules for one episode (their per-episode state lives here)."""

    def __init__(self, task: str, *, general: bool = True, task_tier: bool = True, last_milestone_retry: bool = True,
                 enabled: bool = True):
        import sys2_rules as SR  # openpi examples/robocasa (on sys.path via episode.py)

        self.SR, self.task, self.enabled = SR, task, enabled
        self.general, self.task_tier, self.retry = general, task_tier, last_milestone_retry
        self.state: dict = {}
        self.log: list[dict] = []

    def held(self) -> dict | None:
        return self.SR.pending_resume(self.state) if self.enabled else None

    def apply(self, conv: Conversation, *, judge: str | None, milestone: str, subgoal: str, est: int,
              turn: int) -> dict:
        """The rules on this turn: {subgoal, est, skip_s1, force_steps, stop_episode, requery_s2,
        suppress_task_finish, tx_label, plan, interventions}."""
        plan = plan_text(conv, milestone, subgoal or None)
        if not self.enabled:
            return {"plan": plan, "subgoal": subgoal, "est": est, "skip_s1": False, "force_steps": 0,
                    "stop_episode": False, "requery_s2": False, "suppress_task_finish": False, "interventions": []}
        self.state["judge"] = judge
        r = self.SR.apply_rules(self.task, plan=plan, subgoal=subgoal or "", subgoal_detail=subgoal or "", est=est,
                                state=self.state, general=self.general, task_tier=self.task_tier,
                                task_status="ongoing", last_milestone_retry=self.retry)
        if r.get("interventions"):
            self.log.append({"turn": turn, "interventions": r["interventions"]})
        return r

    def gripper_pin(self, plan: str, subgoal: str) -> dict:
        return self.SR.action_overrides(self.task, plan, subgoal, task_tier=self.task_tier) if self.enabled else {}

    def executed(self, subgoal: str, est: int, step_records: list[dict]) -> None:
        if not self.enabled:
            return
        self.SR.record_executed_subgoal(self.state, subgoal=subgoal, subgoal_detail=subgoal, est=est)
        gw = [x.get("grip_width") for x in step_records if x.get("grip_width") is not None]
        if gw:
            self.state["grip_width"], self.state["grip_width_min"] = float(gw[-1]), float(min(gw))
