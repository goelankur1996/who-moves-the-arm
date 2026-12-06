"""Re-place the evaluation layouts in which any piece stands nearer than MIN_MM or farther than
MAX_MM from the arm's base (PREREG deviation 14), before any scored trial.

The demonstrations put pieces between 161 and 329 mm from the base (10th percentile 182 mm), and
the 4 Dec trials showed that pieces near the near edge fail for every arm whatever they are. A
layout with a piece outside MIN_MM..MAX_MM keeps its id, condition, instruction, target, container,
distractor objects and arm order; only the positions and yaws are drawn again, by the same generator
and clearances, with its own seed, until every piece is inside the band. The original file is kept
as layouts/layouts_v1.json and the replaced images under layouts/img/v1/.

    python scripts/eval_replace_near.py
"""
import json
import math
import os
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import layouts as LY  # noqa: E402

SEED = 20261207
MIN_MM = 200.0   # about the demonstrations' 20th percentile
MAX_MM = 320.0   # inside the demonstrations' farthest piece of every training object (322-329 mm)
PATH, ORIG = "layouts/layouts.json", "layouts/layouts_v1.json"


def in_band(L):
    return all(MIN_MM <= math.hypot(*p["table_mm"]) <= MAX_MM for p in L["pieces"])


def main():
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assert not os.path.exists(ORIG), f"{ORIG} exists: the replacement was done already; stop"
    geo = LY.Geometry(LY.CALIB, LY.BASE)
    data = json.load(open(PATH))
    shutil.copy(PATH, ORIG)
    os.makedirs("layouts/img/v1", exist_ok=True)
    rng = np.random.default_rng(SEED)
    changed = []
    for i, L in enumerate(data["layouts"]):
        if L["set"] != "eval" or in_band(L):
            continue
        target = L["target"]
        others = [p["id"] for p in L["pieces"] if p["role"] != "target"]
        for _ in range(100000):
            N = LY.make_layout(geo, rng, L["layout_id"], "eval", L["condition"], target, L["container"], others, 0)
            if in_band(N):
                break
        else:
            raise RuntimeError(f"no placement inside {MIN_MM}-{MAX_MM} mm for {L['layout_id']}")
        N["arm_order"] = L["arm_order"]
        N["replaced"] = f"positions redrawn (deviation 14): a piece was outside {MIN_MM:.0f}-{MAX_MM:.0f} mm from the base"
        assert N["instruction"] == L["instruction"]
        shutil.move(L["image"], f"layouts/img/v1/{os.path.basename(L['image'])}")
        cv2.imwrite(N["image"], LY.render(geo, N), [cv2.IMWRITE_JPEG_QUALITY, 90])
        old = ", ".join(f"{p['id']} {math.hypot(*p['table_mm']):.0f}" for p in L["pieces"])
        new = ", ".join(f"{p['id']} {math.hypot(*p['table_mm']):.0f}" for p in N["pieces"])
        print(f"  {L['layout_id']}: {old}  ->  {new} mm")
        data["layouts"][i] = N
        changed.append(L["layout_id"])
    data["meta"]["replace_seed"], data["meta"]["distance_band_mm"] = SEED, [MIN_MM, MAX_MM]
    data["meta"]["replaced_layouts"] = changed
    json.dump(data, open(PATH, "w"), indent=1)
    print(f"{len(changed)} evaluation layouts re-placed; original in {ORIG}")


if __name__ == "__main__":
    main()
