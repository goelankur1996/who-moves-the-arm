"""Time one action-chunk computation of a trained policy on this machine, no robot needed.

    python scripts/bench_inference.py                    # B, 20k, on mps and cpu
    python scripts/bench_inference.py --arm C-ACT --devices mps

Splits each call into preprocessing, the model and postprocessing, and syncs the GPU so the
times are real. The first call on each device is the warm-up and is reported separately.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_trials import LocalPolicy as Policy  # noqa: E402

from lerobot.policies.utils import prepare_observation_for_inference  # noqa: E402

REPO = Path(__file__).resolve().parent.parent


def sync(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def vision(pol, device):
    """Time SmolVLA's vision encoder alone on one 512x512 image, per number format and attention code."""
    vm = pol.policy.model.vlm_with_expert.get_vlm_model().vision_model
    cfg = vm.config
    print(f"  vision encoder: {type(vm).__name__}, attention '{getattr(cfg, '_attn_implementation', '?')}', "
          f"{sum(p.numel() for p in vm.parameters()) / 1e6:.0f}M weights, {next(vm.parameters()).dtype}")
    original_attn, original_dtype = cfg._attn_implementation, next(vm.parameters()).dtype

    def timeit(label):
        x = torch.rand(1, 3, 512, 512, device=device, dtype=next(vm.parameters()).dtype)
        with torch.inference_mode():
            for i in range(3):
                sync(device)
                t1 = time.perf_counter()
                out = vm(pixel_values=x).last_hidden_state
                sync(device)
                t2 = time.perf_counter()
        print(f"    {label:28s} whole encoder {1000 * (t2 - t1):6.0f} ms   (last of 3)   tokens {out.shape[1]}")

    for dtype in (original_dtype, torch.float32):
        vm.to(dtype)
        for attn in ("sdpa", "eager"):
            cfg._attn_implementation = attn
            try:
                timeit(f"{str(dtype).split('.')[-1]}, {attn}")
            except Exception as e:
                print(f"    {str(dtype).split('.')[-1]}, {attn}: failed ({str(e)[:80]})")
    vm.to(original_dtype)
    cfg._attn_implementation = original_attn


def breakdown(pol, frame, device):
    """Wrap SmolVLA's main stages with GPU-synced timers and run one call."""
    times, model = {}, pol.policy.model
    targets = {"prepare_images (resize/pad)": (pol.policy, "prepare_images"),
               "embed_image (vision encoder)": (model.vlm_with_expert, "embed_image"),
               "embed_prefix (vision + text)": (model, "embed_prefix"),
               "vlm_with_expert.forward (all)": (model.vlm_with_expert, "forward"),
               "denoise_step (x10)": (model, "denoise_step")}
    originals = {}
    for name, (obj, attr) in targets.items():
        fn = getattr(obj, attr)
        originals[name] = (obj, attr, fn)

        def timed(*a, _fn=fn, _name=name, **k):
            sync(device)
            t = time.perf_counter()
            out = _fn(*a, **k)
            sync(device)
            n, total = times.get(_name, (0, 0.0))
            times[_name] = (n + 1, total + time.perf_counter() - t)
            return out
        setattr(obj, attr, timed)
    pol.reset()
    with torch.inference_mode():
        obs = pol.pre(prepare_observation_for_inference(dict(frame), pol.device, "put the blue B in the mug", "so101_follower"))
        sync(device)
        t = time.perf_counter()
        pol.policy.predict_action_chunk(obs)
        sync(device)
        total = time.perf_counter() - t
    for obj, attr, fn in originals.values():
        setattr(obj, attr, fn)
    print(f"  breakdown of one call ({1000 * total:.0f} ms in all; stages overlap where one calls another):")
    for name, (n, sec) in times.items():
        print(f"    {name:32s} {n:3d} calls  {1000 * sec:7.0f} ms")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="B")
    ap.add_argument("--checkpoint", type=int, default=20000)
    ap.add_argument("--devices", default="mps,cpu")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--profile", action="store_true", help="after the timed runs, profile one call and list the slowest operations")
    ap.add_argument("--breakdown", action="store_true", help="SmolVLA only: time image prep, vision, prefix and denoising separately")
    ap.add_argument("--vision", action="store_true", help="SmolVLA only: time the vision encoder alone in several settings")
    ap.add_argument("--dtypes", default="keep", help="comma-separated: keep (as loaded), float32, bfloat16, float16; each is timed in turn")
    args = ap.parse_args()
    img = cv2.cvtColor(cv2.imread(str(REPO / "layouts/img/S-01.jpg")), cv2.COLOR_BGR2RGB)
    frame = {"observation.state": np.array([68.0, -103.0, 96.0, 73.0, -86.0, 1.5], np.float32),
             "observation.images.scene": img, "observation.images.wrist": img.copy()}
    print(f"torch {torch.__version__}, CPU threads {torch.get_num_threads()} of {os.cpu_count()} cores")
    for k in sorted(os.environ):
        if k.startswith(("OMP_", "MKL_", "PYTORCH_", "VECLIB", "OPENBLAS")):
            print(f"  env {k}={os.environ[k]}")
    for device in args.devices.split(","):
        pol = Policy(args.arm, args.checkpoint, device)
        cfg = pol.policy.config
        print(f"  {args.arm} on {device}: chunk_size {getattr(cfg, 'chunk_size', '?')}, "
              f"n_action_steps {getattr(cfg, 'n_action_steps', '?')}, denoising steps {getattr(cfg, 'num_steps', '-')}")
        ref = None  # the first dtype's actions, to compare the others against (same noise seed)
        for dt in args.dtypes.split(","):
          if dt != "keep":
              pol.policy.to(getattr(torch, dt))
          counts = {}
          for prm in pol.policy.parameters():
              counts[str(prm.dtype)] = counts.get(str(prm.dtype), 0) + prm.numel()
          print(f"  weights ({dt}): " + ", ".join(f"{k} {v / 1e6:.0f}M" for k, v in counts.items()))
          for i in range(args.runs + 1):
              pol.reset()  # empty action queue: every call computes a whole chunk
              with torch.inference_mode():
                  t0 = time.perf_counter()
                  obs = pol.pre(prepare_observation_for_inference(dict(frame), pol.device, "put the blue B in the mug", "so101_follower"))
                  sync(device)
                  t1 = time.perf_counter()
                  torch.manual_seed(0)
                  chunk = pol.policy.predict_action_chunk(obs)
                  sync(device)
                  t2 = time.perf_counter()
                  acts = pol.post(chunk.float())
                  sync(device)
                  t3 = time.perf_counter()
              tag = "warm-up" if i == 0 else f"run {i}"
              print(f"    {tag:8s} total {1000 * (t3 - t0):7.0f} ms   pre {1000 * (t1 - t0):5.0f}   "
                    f"model {1000 * (t2 - t1):7.0f}   post {1000 * (t3 - t2):4.0f}   chunk {tuple(chunk.shape)}")
          acts = acts.float().cpu()
          if ref is None:
              ref = acts
          else:
              print(f"    actions differ from '{args.dtypes.split(',')[0]}' by at most {float((acts - ref).abs().max()):.2f} (joint units)")
        if args.vision:
            vision(pol, device)
        if args.breakdown:
            breakdown(pol, frame, device)
        if args.profile:
            from torch.profiler import ProfilerActivity, profile
            pol.reset()
            with torch.inference_mode(), profile(activities=[ProfilerActivity.CPU]) as prof:
                obs = pol.pre(prepare_observation_for_inference(dict(frame), pol.device, "put the blue B in the mug", "so101_follower"))
                pol.policy.predict_action_chunk(obs)
                sync(device)
            print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=20, max_name_column_width=50))
        del pol


if __name__ == "__main__":
    main()
