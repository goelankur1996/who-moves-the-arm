"""Dev layouts for the same-spot test: one spot, one yaw, one container; only the object changes.

Two spots, taken from the smoke layouts so they are already known to be placeable:
  mid  = S-02's cube spot (about 229 mm from the arm's base; inside the demos' range for all objects)
  near = S-03's D spot   (about 157 mm; at or past the near edge of the demos)
Every piece gets the same yaw (YAW) and goes in the mug. Kind 'dev': not part of any result.
Writes layouts/same_spot.json and layouts/img/SS-*.jpg; no other layout file is touched.

    python scripts/same_spot_layouts.py
"""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import layouts as LY  # noqa: E402

OUT = "layouts/same_spot.json"
YAW = 270.0
CONTAINER = "mug"
SPOTS = {"mid": "S-02", "near": "S-03"}
OBJECTS = {"cube": "orange_cube", "B": "blue_b", "D": "green_d"}


def main():
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    geo = LY.Geometry(LY.CALIB, LY.BASE)
    smoke = {L["layout_id"]: L for L in json.load(open("layouts/smoke.json"))["layouts"]}
    out = []
    for spot, src in SPOTS.items():
        q = np.array([p for p in smoke[src]["pieces"] if p["role"] == "target"][0]["table_mm"])
        assert geo.allowed(q), f"{spot} spot is not allowed by the layout clearances"
        u, v = geo.to_px(q)
        for short, obj in OBJECTS.items():
            lid = f"SS-{spot}-{short}"
            out.append({"layout_id": lid, "set": "same_spot", "condition": "E1",
                        "instruction": f"put {LY.NAMES[obj]} in {LY.NAMES[CONTAINER]}",
                        "target": obj, "container": CONTAINER,
                        "pieces": [{"id": obj, "role": "target",
                                    "table_mm": [round(float(q[0]), 1), round(float(q[1]), 1)],
                                    "pixel": [round(float(u), 1), round(float(v), 1)], "yaw_deg": YAW}],
                        "image": f"layouts/img/{lid}.jpg",
                        "distance_mm": round(float(np.hypot(*q)), 1), "spot_from": src})
    for L in out:
        cv2.imwrite(L["image"], LY.render(geo, L), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"  {L['layout_id']}: {L['instruction']}  ({L['distance_mm']:.0f} mm, yaw {YAW:.0f})")
    with open(OUT, "w") as f:
        json.dump({"meta": {"note": __doc__.strip().splitlines()[0], "yaw_deg": YAW, "spots": SPOTS},
                   "layouts": out}, f, indent=1)
    print(f"{len(out)} same-spot layouts -> {OUT}")


if __name__ == "__main__":
    main()
