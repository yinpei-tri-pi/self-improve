"""The System2 client with the decision's probability: openpi's ``Sys2Client`` request (unchanged: greedy, seed 0, the
training-aligned frame count) plus ``logprobs``, read at the token after ``<decision>``.

``p_expert`` = p(expert) / (p(expert) + p(model)) over the top alternatives of that token (None when the reply has
no decision or neither word is among them). The harness mode takes a step to the expert only when ``p_expert >= tau``.
"""

from __future__ import annotations

import json
import math
import time
import urllib.error
import urllib.request

import sys2_client as S2C  # openpi examples/robocasa (on sys.path via episode.py)


def decision_probability(logprobs: list[dict]) -> float | None:
    """P(expert) at the decision token, from the chat completion's ``logprobs.content``."""
    text = ""
    for i, tok in enumerate(logprobs or []):
        text += tok.get("token", "")
        if text.endswith("<decision>"):
            nxt = logprobs[i + 1] if i + 1 < len(logprobs) else None
            if not nxt:
                return None
            # every variant of a word counts ('model', ' model', 'Model'): their probabilities add up
            seen: dict[str, float] = {}
            for a in (nxt.get("top_logprobs") or []) + [{"token": nxt.get("token", ""), "logprob": nxt.get("logprob")}]:
                if a.get("logprob") is not None:
                    seen.setdefault(a.get("token", ""), float(a["logprob"]))  # one per exact token
            prob = {"expert": 0.0, "model": 0.0}
            for tok, lp in seen.items():
                w = tok.strip().lower()
                if w in prob:
                    prob[w] += math.exp(lp)
            pe, pm = prob["expert"], prob["model"]
            return round(pe / (pe + pm), 4) if pe + pm > 0 else None
    return None


class DecisionClient(S2C.Sys2Client):
    """``chat`` returns, besides text / latency / usage, ``p_expert`` (non-streaming requests only)."""

    def chat(self, system: str, user_text: str, *, image=None, video=None, n_video_frames=None, on_text=None) -> dict:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": self._content(user_text, image=image, video=video)}],
            "max_tokens": self.max_tokens, "temperature": 0.0, "top_p": 1.0, "seed": 0,
            "chat_template_kwargs": {"enable_thinking": False},
            "logprobs": True, "top_logprobs": 5,
        }
        nframes = None
        if video is not None and n_video_frames:  # exactly Sys2Client.chat's frame handling
            nframes = S2C.smart_nframes(int(n_video_frames), S2C.CLIP_FPS, self.video_policy)
            if nframes < 4:
                payload["media_io_kwargs"] = {"video": {"num_frames": nframes, "frame_recovery": True}}
                payload["mm_processor_kwargs"] = {"do_sample_frames": False}
            else:
                payload["media_io_kwargs"] = {"video": {"num_frames": -1, "frame_recovery": True}}
                payload["mm_processor_kwargs"] = {"do_sample_frames": True, "num_frames": nframes}
        body = json.dumps(payload).encode()
        last_err = None
        for attempt in range(self.retries):
            t0 = time.time()
            try:
                req = urllib.request.Request(self.url, data=body, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    d = json.loads(r.read())
                ch = d["choices"][0]
                return {"text": ch["message"]["content"], "latency_s": round(time.time() - t0, 2), "nframes": nframes,
                        "usage": d.get("usage", {}),
                        "p_expert": decision_probability((ch.get("logprobs") or {}).get("content") or [])}
            except (urllib.error.URLError, OSError, KeyError, json.JSONDecodeError) as e:
                last_err = e
                if attempt < self.retries - 1:
                    time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(f"System2 request failed after {self.retries} tries: {last_err}")
