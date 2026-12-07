"""Offline pointing test: can a small, downloadable VLM give arm C's two points as well as Claude?

No robot. Each item is a scene image taken before the arm moved, an instruction, and the true
positions: the piece (from the layout, as placed with the ghost overlay) and the opening of the
named container (scripts/ghost.py RIMS). Items: the 80 demonstrations' first frames, the 30
evaluation layouts' first frames (from C's scored trial; no outcome is read) and the smoke layouts'.

    python scripts/point_bench.py build                 # on the Mac: runs/point_bench/ (images, items, Claude's points)
    python scripts/point_bench.py run --model qwen3vl-4b  # on a GPU machine with the folder copied over
    python scripts/point_bench.py report                # table: hits, errors, latency per model and set

A point "hits" if it lies within the ring arm C draws around it: 22 px for the piece, 34 px for
the container. Small models are asked twice, once per referring expression taken from the
instruction ("put the blue B in the mug" -> "the blue B", "the mug"); Claude answered the whole
instruction once, as in the trials. Latency is per point on the machine that ran it.
"""
import argparse
import csv
import glob
import json
import math
import re
import shutil
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BENCH = REPO / "runs" / "point_bench"
RIMS = {"pink_tumbler": (255.6, 313.0), "mug": (521.0, 250.5)}  # container openings, scripts/ghost.py
RADIUS = {"grasp": 22, "release": 34}                           # arm C's ring radii (arm_c/marks.py)
MODELS = {
    "qwen3vl-2b": ("qwen", "Qwen/Qwen3-VL-2B-Instruct"),
    "qwen3vl-4b": ("qwen", "Qwen/Qwen3-VL-4B-Instruct"),
    "qwen3vl-8b": ("qwen", "Qwen/Qwen3-VL-8B-Instruct"),
    "molmo2-4b": ("molmo", "allenai/Molmo2-4B"),
    "molmo2-8b": ("molmo", "allenai/Molmo2-8B"),
}


def split_instruction(text):
    m = re.match(r"put (.+) in (the .+)$", text.strip())
    assert m, f"unexpected instruction: {text}"
    return m.group(1), m.group(2)


# ---------------------------------------------------------------- build (Mac)

def build():
    if BENCH.exists():
        shutil.rmtree(BENCH)
    (BENCH / "img").mkdir(parents=True)
    layouts = {L["layout_id"]: L for L in json.load(open(REPO / "layouts/layouts.json"))["layouts"]}
    layouts.update({L["layout_id"]: L for L in json.load(open(REPO / "layouts/smoke.json"))["layouts"]})
    items = []

    def add(item_id, set_name, image_src, L, claude):
        tgt = [p for p in L["pieces"] if p["role"] == "target"][0]
        dst = BENCH / "img" / f"{item_id}{Path(image_src).suffix}"
        shutil.copy(image_src, dst)
        obj, cont = split_instruction(L["instruction"])
        items.append({"id": item_id, "set": set_name, "image": f"img/{dst.name}", "instruction": L["instruction"],
                      "object": obj, "container": cont, "condition": L.get("condition", ""),
                      "truth": {"grasp": tgt["pixel"], "release": list(RIMS[L["container"]])},
                      "claude": claude})

    marks = json.load(open(REPO / "results/marks_demos.json"))
    for e, d in sorted(marks.items(), key=lambda kv: int(kv[0])):
        c = next(c for c in d["candidates"] if c.get("decision") == "approved")
        add(f"demo{int(e):03d}", "demo", REPO / f"results/marks_demos/frame0/ep{int(e):03d}.png", layouts[d["layout_id"]],
            {"grasp": c["grasp"], "release": c["release"], "latency_s": c.get("latency_s")})
    rows = list(csv.DictReader(open(REPO / "results/trials.csv")))
    for kind, set_name in (("scored", "eval"), ("smoke", "smoke")):
        seen = set()
        for r in rows:
            if r["kind"] != kind or r["arm"] != "C" or r["void"] == "True" or not r.get("model_repo", "").endswith("_r2"):
                continue
            L = layouts.get(r["layout_id"])
            if L is None or r["layout_id"] in seen or L["set"] not in ("eval", "smoke"):
                continue
            seen.add(r["layout_id"])
            add(f"{set_name}_{r['layout_id']}", set_name, REPO / "runs" / r["trial_id"] / "frame0.jpg", L,
                {"grasp": json.loads(r["marks_grasp"]), "release": json.loads(r["marks_release"]),
                 "latency_s": float(r["marks_latency_s"] or 0)})
    json.dump(items, open(BENCH / "items.json", "w"), indent=1)
    sets = {s: sum(i["set"] == s for i in items) for s in ("demo", "eval", "smoke")}
    print(f"{len(items)} items {sets} -> {BENCH.relative_to(REPO)}")


# ---------------------------------------------------------------- run (GPU machine)

def parse_qwen(text, w, h):
    m = re.search(r'"point_2d"\s*:\s*\[\s*([\d.]+)\s*,\s*([\d.]+)\s*\]', text) or re.search(r"\[\s*([\d.]+)\s*,\s*([\d.]+)\s*\]", text)
    return None if not m else [float(m.group(1)) / 1000 * w, float(m.group(2)) / 1000 * h]


def parse_molmo(text, w, h):
    m = re.search(r'coords="([0-9\t:;, .]+)"', text)
    if not m:
        m2 = re.search(r'x\d*="([\d.]+)"\s+y\d*="([\d.]+)"', text)  # older Molmo format, percent of size
        return None if not m2 else [float(m2.group(1)) / 100 * w, float(m2.group(2)) / 100 * h]
    first = m.group(1).split(";")[0].split()
    if len(first) < 4:
        return None
    return [float(first[2]) / 1000 * w, float(first[3]) / 1000 * h]  # "<image> <point id> <x> <y>", scaled by 1000


def run(model_key, device):
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    family, repo = MODELS[model_key]
    proc = AutoProcessor.from_pretrained(repo, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(repo, trust_remote_code=True, dtype="auto").to(device).eval()
    items = json.load(open(BENCH / "items.json"))

    def ask(img, ref):
        prompt = (f"Point to {ref}." if family == "molmo" else
                  f'Point to {ref}. Answer only with JSON: [{{"point_2d": [x, y], "label": "{ref}"}}]')
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
        inputs = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                          return_tensors="pt").to(device)
        t = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=96, do_sample=False)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t) * 1000
        text = proc.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=False)
        w, h = img.size
        return (parse_molmo if family == "molmo" else parse_qwen)(text, w, h), ms, text

    ask(Image.open(BENCH / items[0]["image"]).convert("RGB"), "the table")  # warm-up
    preds = {}
    for i, it in enumerate(items):
        img = Image.open(BENCH / it["image"]).convert("RGB")
        g, gms, gt = ask(img, it["object"])
        r, rms, rt = ask(img, it["container"])
        preds[it["id"]] = {"grasp": g, "release": r, "ms": [round(gms, 1), round(rms, 1)], "raw": [gt[:200], rt[:200]]}
        print(f"  {model_key}: {i + 1}/{len(items)}", end="\r", flush=True)
    json.dump({"model": model_key, "repo": repo, "device": device,
               "gpu": torch.cuda.get_device_name(0) if device.startswith("cuda") else device, "preds": preds},
              open(BENCH / f"pred_{model_key}.json", "w"), indent=1)
    print(f"\n{model_key}: wrote {BENCH / f'pred_{model_key}.json'}")


# ---------------------------------------------------------------- report

def report():
    items = json.load(open(BENCH / "items.json"))
    models = {"claude-opus-5-5": {it["id"]: it["claude"] for it in items}}
    for f in sorted(glob.glob(str(BENCH / "pred_*.json"))):
        d = json.load(open(f))
        models[d["model"]] = d["preds"]
    rows = []
    for name, preds in models.items():
        for s in ("demo", "eval", "smoke", "all"):
            its = [it for it in items if s == "all" or it["set"] == s]
            if not its:
                continue
            res = {"model": name, "set": s, "n": len(its)}
            for k in ("grasp", "release"):
                errs = []
                for it in its:
                    p = preds.get(it["id"], {}).get(k)
                    errs.append(math.inf if p is None else math.dist(p, it["truth"][k]))
                res[f"{k}_hit"] = round(100 * sum(e <= RADIUS[k] for e in errs) / len(errs))
                res[f"{k}_median_px"] = round(statistics.median(errs), 1) if any(math.isfinite(e) for e in errs) else ""
            both = [all(math.dist(preds[it["id"]][k], it["truth"][k]) <= RADIUS[k] if preds.get(it["id"], {}).get(k) else False
                        for k in ("grasp", "release")) for it in its]
            res["both_hit"] = round(100 * sum(both) / len(both))
            if name.startswith("claude"):
                lat = [preds[it["id"]].get("latency_s") for it in its if preds[it["id"]].get("latency_s")]
                res["latency_ms"] = round(1000 * statistics.median(lat)) if lat else ""
            else:
                lat = [m for it in its for m in preds[it["id"]]["ms"]]
                res["latency_ms"] = round(statistics.median(lat))
            rows.append(res)
    out = REPO / "results" / "point_bench.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"{'model':16s} {'set':6s} {'n':>3s} {'piece hit':>9s} {'cont. hit':>9s} {'both':>5s} {'piece px':>8s} {'cont. px':>8s} {'ms':>6s}")
    for r in rows:
        print(f"{r['model']:16s} {r['set']:6s} {r['n']:3d} {r['grasp_hit']:8d}% {r['release_hit']:8d}% {r['both_hit']:4d}% "
              f"{str(r['grasp_median_px']):>8s} {str(r['release_median_px']):>8s} {str(r['latency_ms']):>6s}")
    print(f"table: {out.relative_to(REPO)}  (Claude's latency is per call for both points, the others' per point)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["build", "run", "report"])
    ap.add_argument("--model", choices=list(MODELS))
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.step == "build":
        build()
    elif a.step == "run":
        assert a.model, "--model"
        run(a.model, a.device)
    else:
        report()
