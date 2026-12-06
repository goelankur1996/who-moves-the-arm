"""Replace the smoke layouts whose piece stands nearer than MIN_MM to the arm's base (PREREG
deviation 13). S-03 (157 mm) and S-05 (162 mm) sat at or past the near edge of the demonstrations
(10th percentile 182 mm); every arm failed them in every trial so far, so they tell the
checkpoints apart no better than an empty trial. Each is replaced by a new layout with the same
object and container (S-06 for S-03, S-07 for S-05), drawn by the same generator and clearances
with its own seed, keeping only positions between MIN_MM and MAX_MM from the base (mid-range for the demonstrations). The replaced layouts stay
in layouts/smoke.json with set "smoke_retired" (their trials stay in results/trials.csv) and are no
longer run by --smoke.

    python scripts/smoke_replace_near.py
"""
import json
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import layouts as LY  # noqa: E402

SEED = 20261206
MIN_MM = 200.0  # about the demonstrations' 20th percentile; S-01, S-02 and S-04 are at 205-262 mm
MAX_MM = 280.0  # and not past their 85th percentile either, so the replacements sit mid-range
PATH = "layouts/smoke.json"
REPLACE = {"S-03": "S-06", "S-05": "S-07"}


def main():
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    geo = LY.Geometry(LY.CALIB, LY.BASE)
    data = json.load(open(PATH))
    have = {L["layout_id"] for L in data["layouts"]}
    assert not set(REPLACE.values()) & have, "the replacements exist already; stop"
    rng = np.random.default_rng(SEED)
    new = []
    for old_id, new_id in REPLACE.items():
        old = next(L for L in data["layouts"] if L["layout_id"] == old_id)
        for _ in range(10000):
            L = LY.make_layout(geo, rng, new_id, "smoke", old["condition"], old["target"], old["container"], [], 0)
            dist = math.hypot(*L["pieces"][0]["table_mm"])
            if MIN_MM <= dist <= MAX_MM:
                break
        else:
            raise RuntimeError(f"no position {MIN_MM}-{MAX_MM} mm from the base for {new_id}")
        L["replaces"] = old_id
        cv2.imwrite(L["image"], LY.render(geo, L), [cv2.IMWRITE_JPEG_QUALITY, 90])
        old["set"] = "smoke_retired"
        old["retired_because"] = f"nearer than {MIN_MM:.0f} mm to the arm's base (deviation 13); replaced by {new_id}"
        new.append(L)
        print(f"  {new_id} (replaces {old_id}): {L['instruction']}, {dist:.0f} mm from the base")
    data["layouts"] += new
    data["meta"]["replace_seed"], data["meta"]["distance_band_mm"] = SEED, [MIN_MM, MAX_MM]
    json.dump(data, open(PATH, "w"), indent=1)
    print(f"{PATH}: smoke set is now {[L['layout_id'] for L in data['layouts'] if L['set'] == 'smoke']}")


if __name__ == "__main__":
    main()
