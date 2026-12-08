"""Study 2's new objects and container, cut out of two scene-camera frames (8 Dec 2026):
calib/study2_candidates.jpg (every candidate on the table) and calib/study2_empty.jpg (the empty
table, same camera, arm and room). Used instead of photographing each object with
scripts/capture_object.py; the result has the same form (layouts/objects/<name>.png / .json).

    python3 scripts/extract_objects.py     # also writes layouts/objects/extract_check.jpg

Pieces: the outline is where the colour changed or the pixel got much darker between the frames (grey
shadows on the white table are left out), within a small disc around the object, as a convex hull. Each is mapped onto
the table plane like a photographed piece (yaw 0 = as it lay).
The container (yellow bowl) was photographed off its mark, so its picture is moved onto the pink
tumbler's mark, scaled by the change in pixels per mm between the two spots (camera perspective),
and pasted on the empty frame; that is <name>_scene.jpg, the empty frame is <name>_empty.jpg.
Its rim ellipse is fitted to the moved outline.
"""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import layouts as LY  # noqa: E402
import capture_object as CO  # noqa: E402

FULL, EMPTY = "calib/study2_candidates.jpg", "calib/study2_empty.jpg"
# name, phrase, centre (u, v) and search radius in px in FULL, picked by eye (study2_keep_away_v1.png)
PIECES = [("yellow_a", "the yellow A", (287, 227), 12),
          ("pink_cylinder", "the pink cylinder", (468, 229), 12),
          ("black_cap", "the black cap", (309, 305), 16),
          ("red_block", "the red block", (427, 305), 10)]
CONTAINER = ("yellow_bowl", "the yellow bowl", (238, 241), 37, "pink_tumbler")


def object_mask(full, empty, centre, radius):
    """The object at `centre`: pixels within `radius` that changed in colour (Lab a, b) or got much
    darker (grey shadows only get a little darker and keep their colour); the component at the centre,
    as its convex hull (fills letter holes, drops small bites)."""
    u, v = centre
    fl = cv2.cvtColor(full, cv2.COLOR_BGR2LAB).astype(int)
    el = cv2.cvtColor(empty, cv2.COLOR_BGR2LAB).astype(int)
    dl = fl[..., 0] - el[..., 0]
    dab = np.hypot(fl[..., 1] - el[..., 1], fl[..., 2] - el[..., 2])
    m = ((dab > 12) | (dl < -55)).astype(np.uint8) * 255
    disc = np.zeros_like(m)
    cv2.circle(disc, (u, v), radius, 255, -1)
    m &= disc
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=lambda c: cv2.pointPolygonTest(c, (float(u), float(v)), True))
    c = cv2.convexHull(c)
    out = np.zeros_like(m)
    cv2.drawContours(out, [c], -1, 255, -1)
    return out, c


def px_per_mm(geo, uv):
    q = geo.to_mm(uv)
    a, b = geo.to_px(q + [-5, 0]), geo.to_px(q + [5, 0])
    c, d = geo.to_px(q + [0, -5]), geo.to_px(q + [0, 5])
    return (np.linalg.norm(b - a) + np.linalg.norm(d - c)) / 20


def main():
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    geo = LY.Geometry(LY.CALIB, LY.BASE)
    full, empty = cv2.imread(FULL), cv2.imread(EMPTY)
    check = full.copy()
    for name, phrase, centre, half in PIECES:
        mask, c = object_mask(full, empty, centre, half)
        CO.save_piece(geo, full, mask, c, name, phrase, photo=FULL)
        cv2.drawContours(check, [c], -1, (255, 90, 0), 1, cv2.LINE_AA)
    name, phrase, centre, half, mark = CONTAINER
    mask, c = object_mask(full, empty, centre, half)
    m = cv2.moments(mask)
    uc, vc = m["m10"] / m["m00"], m["m01"] / m["m00"]
    cv2.drawContours(check, [c], -1, (255, 90, 0), 1, cv2.LINE_AA)
    # where the bowl sits on the mark: its base centre goes where the tumbler's base centre is.
    # The mark is the tumbler's rim centre; use it as the bowl's outline centre (same convention as RIMS).
    tu, tv = LY.CONTAINER_PX[mark]
    s = px_per_mm(geo, (tu, tv)) / px_per_mm(geo, (uc, vc))
    M = np.float32([[s, 0, tu - s * uc], [0, s, tv - s * vc]])
    h, w = full.shape[:2]
    moved = cv2.warpAffine(full, M, (w, h), flags=cv2.INTER_LINEAR)
    mmask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST)
    scene = empty.copy()
    scene[mmask > 0] = moved[mmask > 0]
    cs, _ = cv2.findContours(mmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    (ru, rv), (da, db), ang = cv2.fitEllipse(max(cs, key=cv2.contourArea))
    os.makedirs(CO.OUT, exist_ok=True)
    cv2.imwrite(f"{CO.OUT}/{name}_empty.jpg", empty, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(f"{CO.OUT}/{name}_scene.jpg", scene, [cv2.IMWRITE_JPEG_QUALITY, 95])
    meta = {"name": name, "kind": "container", "phrase": phrase, "mark": mark,
            "rim": [round(ru, 1), round(rv, 1), round(da / 2, 1), round(db / 2, 1)], "rim_angle_deg": round(ang, 1),
            "moved_from_px": [round(uc, 1), round(vc, 1)], "scale": round(float(s), 3), "photo": FULL}
    json.dump(meta, open(f"{CO.OUT}/{name}.json", "w"), indent=1)
    print(f"saved {CO.OUT}/{name}.json: on the {mark} mark, rim {meta['rim']}, scaled x{s:.2f}")
    cv2.imwrite(f"{CO.OUT}/extract_check.jpg", np.hstack([check, scene]))


if __name__ == "__main__":
    main()
