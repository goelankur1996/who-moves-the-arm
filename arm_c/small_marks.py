"""Arm C-Q's marks: the same two rings as arm C, but the two points come from a small,
downloadable VLM (Qwen3-VL-2B by default) running on the model server, instead of from Claude.

Deviation 15. Everything after the points is arm C's: the same trained policy (C's checkpoint),
the same ring colours, radii and drawing (arm_c.marks.draw), on the first scene frame only.
The question is only whether the supervisor can be swapped for a small model without retraining.

The points are asked for exactly as in the offline pointing test (scripts/point_bench.py): one
question per referring expression taken from the instruction ("put the blue B in the mug" ->
"the blue B", "the mug"), same prompt, greedy decoding, same parser. Greedy decoding gives the
same answer every time, so there is one attempt (Claude gets up to three because its answers
vary); no valid point is scored as a failure, as for Claude.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from point_bench import MODELS, parse_qwen, split_instruction  # noqa: E402

from arm_c.marks import H, W, NoMarks  # noqa: E402


class SmallPointer:
    """A Qwen3-VL model loaded on the GPU machine. point() is called with the GPU lock held."""

    def __init__(self, model_key="qwen3vl-2b", device="cuda"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        family, repo = MODELS[model_key]
        assert family == "qwen", f"only the Qwen3-VL models are wired up here, not {model_key}"
        self.key, self.repo, self.device, self.torch = model_key, repo, device, torch
        self.proc = AutoProcessor.from_pretrained(repo)
        self.model = AutoModelForImageTextToText.from_pretrained(repo, dtype="auto").to(device).eval()
        print(f"pointer loaded: {repo} on {device}")

    def _ask(self, img, ref):
        prompt = f'Point to {ref}. Answer only with JSON: [{{"point_2d": [x, y], "label": "{ref}"}}]'
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
        inputs = self.proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                               return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=96, do_sample=False)
        text = self.proc.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=False)
        return parse_qwen(text, *img.size), text[:200]

    def marks(self, rgb, instruction):
        """{"grasp": [u, v], "release": [u, v], "attempts": 1, "latency_s", "raw", "model"}; raises NoMarks."""
        from PIL import Image
        assert rgb.shape == (H, W, 3), f"expected a {H}x{W} RGB frame, got {rgb.shape}"
        img = Image.fromarray(rgb)
        obj, cont = split_instruction(instruction)
        t0 = time.time()
        g, gt = self._ask(img, obj)
        r, rt = self._ask(img, cont)
        ok = lambda p: p is not None and 0 <= p[0] < W and 0 <= p[1] < H  # noqa: E731
        if not (ok(g) and ok(r)):
            raise NoMarks(f"{self.key}: no valid point: {[gt, rt]}")
        return {"grasp": [round(g[0], 1), round(g[1], 1)], "release": [round(r[0], 1), round(r[1], 1)],
                "attempts": 1, "latency_s": round(time.time() - t0, 2), "raw": [gt, rt], "model": self.repo}
