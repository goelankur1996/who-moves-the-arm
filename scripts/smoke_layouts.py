"""The 5 smoke-test layouts: E1-style (target alone, training objects), not among the 30
evaluation layouts. PREREG: each run's checkpoint is chosen by a 5-trial smoke test on such layouts.

Same generator and clearances as scripts/layouts.py, own seed (20261127), own ids S-01 to S-05.
Writes layouts/smoke.json and layouts/img/S-0*.jpg; layouts/layouts.json is not touched.

    python scripts/smoke_layouts.py
"""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import layouts as LY  # noqa: E402

SEED = 20261127
OUT = "layouts/smoke.json"


def main():
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # paths are relative to the repo
    geo = LY.Geometry(LY.CALIB, LY.BASE)
    rng = np.random.default_rng(SEED)
    smoke = [LY.make_layout(geo, rng, f"S-{i + 1:02d}", "smoke", "E1", o, c, [], i)
             for i, (o, c) in enumerate(LY.pairs_balanced(rng, LY.TRAIN, 5))]
    for L in smoke:
        cv2.imwrite(L["image"], LY.render(geo, L), [cv2.IMWRITE_JPEG_QUALITY, 90])
    meta = json.load(open(f"{LY.OUT}/layouts.json"))["meta"]
    with open(OUT, "w") as f:
        json.dump({"meta": {**meta, "smoke_seed": SEED}, "layouts": smoke}, f, indent=1)
    for L in smoke:
        print(f"  {L['layout_id']}: {L['instruction']}")
    print(f"{len(smoke)} smoke layouts -> {OUT}")


if __name__ == "__main__":
    main()
