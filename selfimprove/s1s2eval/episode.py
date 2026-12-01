"""One closed-loop RoboCasa episode with System1 + the self-improvement System2 (run in the RoboCasa python).

The episode setup, System1's segment runner and the rollout limit are openpi's ``examples/robocasa/combined_eval.py``
(imported, unchanged): the recorded episode's first state, its task goal (``ep_meta['lang']``), the per-task official
step limit, ``run_s1_segment`` (websocket to the S1 server, re-plans every 16 steps, its stop rule). What is new: the
System2 turns (``s2.Conversation``: the training prompt, the ongoing milestone view), the clip (training's
``clip_steps``), the gripper status (training's rule), and System1's estimated length / budget per subgoal
(``steps.for_subgoal``: the new System2 predicts no estimated step).

Language steering (``steering.Steering``: openpi's sys2_rules on the old checklist rebuilt from the new System2's state;
the step table gives the estimated step the rules start from).

Modes: ``s1s2`` -- every step runs on System1 (System2's decision is recorded, and the next prompt says "executed by
the model"); ``s1s2h`` -- a step System2 gives to the expert runs on the harness (``expert_fn``; later).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

OPENPI = Path(os.environ.get("SI_OPENPI_DIR", "~/openpi-si")).expanduser()
sys.path.insert(0, str(OPENPI / "examples" / "robocasa"))
os.environ.setdefault("SYS2_REPO", str(Path("~/sys2_train_eval").expanduser()))

import combined_eval as CE  # noqa: E402
import subtask_eval as SE  # noqa: E402
import sys2_client as S2C  # noqa: E402
from robocasa.scripts.dataset_scripts.playback_dataset import reset_to  # noqa: E402
from robocasa.scripts.eval.subtask_env import base_reference, images_from_obs, make_camera_env, raw_state_from_obs  # noqa: E402
import robocasa.utils.lerobot_utils as LU  # noqa: E402

from . import steps as ST  # noqa: E402
from .s2 import Conversation, clip_frame_indices, parse  # noqa: E402
from .steering import Steering, plan_text  # noqa: E402


def gripper_status(grip_cmds: list[float], window: int = 5) -> str:
    """Training's rule (rows_v2.gripper_status): the commanded gripper over the segment's last window+1 steps,
    all one sign -> close / open, mixed -> unsure."""
    a = np.asarray(grip_cmds[-(window + 1):], float)
    if a.size == 0:
        return "open"
    s = np.sign(a)
    if len(set(s.tolist())) > 1:
        return "unsure"
    return "close" if s[-1] > 0 else "open"


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=str))


def _write_clip(frames: list[np.ndarray], path: Path) -> int:
    """The segment's clip as System2 trains on it: 256x768 tiles, training's frame choice, 4 fps h264."""
    import subprocess

    idx = clip_frame_indices(len(frames))
    tiles = [CE._model_tile(frames[i]) for i in idx]
    h, w = tiles[0].shape[:2]
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "4",
           "-i", "-", "-an", "-vcodec", "libx264", "-crf", "26", "-pix_fmt", "yuv420p", str(path)]
    subprocess.run(cmd, input=b"".join(np.ascontiguousarray(t, np.uint8).tobytes() for t in tiles), check=True)
    return len(tiles)


def run_episode(lerobot_dir: Path, ep_index: int, s1_client, s2_client, out_dir: Path, *, args, norm_stats,
                step_table: dict, mode: str = "s1s2", steer_cfg: dict | None = None, expert_fn=None,
                max_turns: int = 100) -> dict:
    """One episode; writes <out_dir>/<Task>__target__episode_NNNNNN/{episode.json, turnNN/scene.png|clip.mp4}."""
    t0 = time.time()
    ld = Path(lerobot_dir)
    task = CE._task_name_from_lerobot_dir(ld)
    ep_meta = LU.get_episode_meta(ld, ep_index)
    goal = (ep_meta.get("lang") or "").strip()
    ep_dir = out_dir / f"{task}__target__episode_{int(ep_index):06d}"
    ep_dir.mkdir(parents=True, exist_ok=True)
    steer_cfg = dict(steer_cfg or {})
    doc = {"task_name": task, "episode_index": int(ep_index), "instruction": goal, "mode": mode, "steering": steer_cfg,
           "lerobot_dir": str(ld), "turns": [], "s2_system_prompt": None, "error": None}
    stop_cfg = CE.StopConfig(progress_thresh=args.stop_progress, eps=args.stop_eps, window=args.stop_window)
    cap = int(args.max_steps_cap)
    env = None
    try:
        env = make_camera_env(str(ld), camera_h=CE._capture_size(args), camera_w=CE._capture_size(args))
        limit = CE.rollout_limit_for(task, args)
        max_steps = int(limit["max_official_steps"]) if limit.get("max_official_steps") else 10 ** 9
        doc["rollout_limit"] = limit
        states = LU.get_episode_states(ld, ep_index)
        reset_to(env, dict(states=states[0], model=LU.get_episode_model_xml(ld, ep_index), ep_meta=json.dumps(ep_meta)))
        obs = env._get_observations(force_update=True)
        base_pos_ref, base_yaw_ref = base_reference(obs)
        steer = Steering(task, **steer_cfg)
        conv = Conversation(goal)

        def ask(system: str, user: str, **media) -> tuple[dict, dict]:
            t = time.time()
            r = s2_client.chat(system, user, **media)
            return parse(r["text"]), {"user": user, "raw": r["text"], "s2_s": round(time.time() - t, 2),
                                      "usage": r.get("usage"), "p_expert": r.get("p_expert")}

        system, user = conv.first_prompt()
        doc["s2_system_prompt"] = system
        scene = ep_dir / "turn00" / "scene.png"
        S2C.write_image(CE._model_tile_from_obs(obs), scene)
        last_ask = (system, user, {"image": scene})
        reply, info = ask(system, user, image=scene)
        doc["turns"].append({"turn": 0, **info, "parsed": reply})
        last_cmd_grip, steps_used, term, zero_streak, skips = 0.0, 0, None, 0, 0
        for k in range(1, max_turns + 1):
            if steps_used >= max_steps:
                term = "max_official_steps"
                break
            rec: dict = {"turn": k}
            held = steer.held()
            if held:  # a rule borrowed the last turn: its held subgoal runs now, System2 is not asked
                subgoal, milestone, decision = held["subgoal"], conv.current_milestone, None
                sz = ST.for_subgoal(subgoal, step_table, cap=cap)
                est = int(held.get("est") or sz["est_length"])
                rr = {"skip_s1": False, "force_steps": 0, "stop_episode": False, "interventions": [],
                      "plan": plan_text(conv, milestone, subgoal)}
                rec.update(held_by_rule=held.get("rule"))
            else:
                if not reply["ok"]:
                    term = "s2_unparsed"
                    break
                conv.observe(reply)
                judge, subgoal = reply["judge"], reply.get("subgoal") or ""
                milestone, decision = reply.get("milestone") or conv.current_milestone, reply.get("decision")
                sz = ST.for_subgoal(subgoal or "-", step_table, cap=cap)
                rr = steer.apply(conv, judge=judge, milestone=milestone, subgoal=subgoal, est=sz["est_length"], turn=k)
                if judge in ("task_finish", "task_failed") and not rr.get("suppress_task_finish"):
                    term = f"s2_{judge}"
                    break
                if rr.get("stop_episode"):
                    term = "rule_stop"
                    break
                subgoal, est = (rr.get("subgoal") or subgoal), int(rr.get("est") or sz["est_length"])
                if not subgoal:
                    term = "no_subgoal"
                    break
                if rr.get("skip_s1"):  # the rules dropped this segment: ask System2 again on the same clip
                    skips += 1
                    doc["turns"].append({**rec, "skipped_by_rule": True, "subgoal": subgoal,
                                         "interventions": rr.get("interventions")})
                    if skips >= int(args.max_s2_calls_safety):
                        term = "max_s2_calls_safety"
                        break
                    reply, info = ask(last_ask[0], last_ask[1], **last_ask[2])
                    continue
                if rr.get("requery_s2"):
                    rec["requery_s2_ignored"] = True  # the new System2 never sees the rules' plan: same answer
                sz = ST.for_subgoal(subgoal, step_table, cap=cap)
            skips = 0
            by = "agent" if (mode == "s1s2h" and decision == "expert" and expert_fn is not None) else "s1"
            step = conv.add_step(milestone, subgoal, by, decision)
            force = int(rr.get("force_steps") or 0)
            budget = force if force > 0 else (sz["budget"] if est == sz["est_length"] else min(cap, 2 * est))
            budget = min(budget, max_steps - steps_used)
            pin = steer.gripper_pin(rr.get("plan") or plan_text(conv, milestone, subgoal), subgoal)
            anchor = env._get_observations(force_update=True)
            if by == "agent":
                roll = expert_fn(env, step, goal, budget)
            else:
                roll = CE.run_s1_segment(
                    env, s1_client, subgoal_text=subgoal, task_goal=goal, est_length=est,
                    base_pos_ref=base_pos_ref, base_yaw_ref=base_yaw_ref, anchor_imgs=images_from_obs(anchor),
                    anchor_state=raw_state_from_obs(anchor), resize=args.resize_size, replan_steps=args.replan_steps,
                    budget=budget, stop_cfg=stop_cfg, norm_stats=norm_stats, last_cmd_grip_init=last_cmd_grip,
                    zero_arm_in_base=not args.no_zero_arm_in_base, act_override=pin or None, force_steps=min(force, budget))
            frames = roll.pop("_clean_frames")
            step_records = roll.pop("_step_records", []) or []
            for x in ("_applied_actions", "_motion"):
                roll.pop(x, None)
            steer.executed(subgoal, est, step_records)
            n = int(roll["n_steps"])
            steps_used += n
            zero_streak = 0 if n > 0 else zero_streak + 1
            last_cmd_grip = float(roll.get("last_cmd_grip", last_cmd_grip))
            env_success = bool(env._check_success())
            rec.update(subgoal=subgoal, s2_subgoal=reply.get("subgoal") if not held else None, milestone=step.milestone,
                       decision=decision, executed_by=by, est_length=est, budget=budget, step_type=sz["type"],
                       force_steps=force, gripper_pin=pin or None, interventions=rr.get("interventions") or [],
                       n_steps=n, stop_reason=roll.get("stop_reason"), steps_used=steps_used, env_success=env_success)
            if env_success:
                doc["turns"].append(rec)
                term = "env_success"
                break
            if zero_streak >= int(args.max_s2_calls_safety):
                doc["turns"].append(rec)
                term = "max_s2_calls_safety"
                break
            if not frames:  # nothing ran: show the scene as a still clip
                frames = [SE._stacked_from_obs(anchor)] * 2
            clip = ep_dir / f"turn{k:02d}" / "clip.mp4"
            rec["clip_frames"] = _write_clip(frames, clip)
            rec["gripper"] = grip = gripper_status(roll.get("grip_cmds") or [])
            system, user = conv.turn_prompt(grip, "ongoing")
            last_ask = (system, user, {"video": clip, "n_video_frames": rec["clip_frames"]})
            reply, info = ask(system, user, video=clip, n_video_frames=rec["clip_frames"])
            rec.update(**info, parsed=reply)
            doc["turns"].append(rec)
            _write_json(ep_dir / "episode.json", doc)
        else:
            term = "max_turns"
        doc["termination"] = term
        doc["episode_success"] = bool(env._check_success())
        doc["n_env_steps"] = steps_used
        doc["rule_interventions"] = steer.log
        doc["n_rule_interventions"] = sum(len(x["interventions"]) for x in steer.log)
    except Exception as exc:  # noqa: BLE001 - an episode's error is recorded, the run goes on
        import traceback

        doc["error"] = f"{type(exc).__name__}: {exc}"
        doc["traceback"] = traceback.format_exc()[-4000:]
        doc.setdefault("episode_success", bool(env._check_success()) if env is not None else False)
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:  # noqa: BLE001
                pass
    doc["n_turns"] = len(doc["turns"])
    doc["decisions"] = {d: sum(1 for t in doc["turns"] if t.get("decision") == d) for d in ("model", "expert")}
    doc["seconds"] = round(time.time() - t0, 1)
    _write_json(ep_dir / "episode.json", doc)
    return doc
