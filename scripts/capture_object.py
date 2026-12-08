"""Photograph a new object or container with the scene camera, for Study 2's layouts.

    python scripts/capture_object.py piece eraser "the eraser"
    python scripts/capture_object.py container bowl "the bowl" --mark mug

Arm at its start pose, room set up as for trials (board, blinds, lights).

piece: the object is photographed at one fixed table spot (the same-spot "mid" spot, about
  229 mm from the base, marked by a crosshair). Two frames: the spot empty, then the object on it.
  Their difference gives the object's outline; it is mapped onto the table plane (6 px per mm)
  and saved as layouts/objects/<name>.png (top-down picture with transparency) and <name>.json
  (phrase, size in mm). The reference images then draw it at any spot and turn, like the
  drawn pieces (scripts/layouts.py).
container: photographed on one of the two container marks (--mark), which it will occupy in its
  layouts. Two frames: the mark empty (take the usual container off), then the new container on
  it. Saved as <name>_empty.jpg, <name>_scene.jpg and <name>.json with its rim ellipse.

Keys: space take the frame / save   r start again   q quit.
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import layouts as LY  # noqa: E402
from ghost import open_camera  # noqa: E402

OUT = "layouts/objects"
PPM = 6           # patch pixels per mm, as in layouts.piece_patch
DIFF = 35         # colour difference that counts as "changed"
WIN = "capture"


def spot_mid(geo):
    smoke = {L["layout_id"]: L for L in json.load(open("layouts/smoke.json"))["layouts"]}
    q = np.array([p for p in smoke["S-02"]["pieces"] if p["role"] == "target"][0]["table_mm"])
    return q, geo.to_px(q)


def change_mask(a, b, centre, radius):
    d = cv2.absdiff(a, b).max(axis=2)
    m = (d > DIFF).astype(np.uint8) * 255
    keep = np.zeros_like(m)
    cv2.circle(keep, (int(centre[0]), int(centre[1])), int(radius), 255, -1)
    m &= keep
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None, None
    c = max(cs, key=cv2.contourArea)
    out = np.zeros_like(m)
    cv2.drawContours(out, [c], -1, 255, -1)
    return out, c


def grab(cap, prompt, overlay):
    while True:
        ok, f = cap.read()
        if not ok:
            continue
        view = f.copy()
        overlay(view)
        cv2.rectangle(view, (0, 0), (640, 26), (255, 255, 255), -1)
        cv2.putText(view, prompt, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.imshow(WIN, cv2.resize(view, (1280, 960)))
        k = cv2.waitKey(30) & 0xFF
        if k == ord(" "):
            frames = [cap.read()[1] for _ in range(5)]  # a few frames, median: less sensor noise
            return np.median(np.stack(frames), axis=0).astype(np.uint8)
        if k in (ord("q"), 27):
            raise SystemExit("quit; nothing saved")


def confirm(img, c, text):
    view = img.copy()
    cv2.drawContours(view, [c], -1, (255, 90, 0), 2, cv2.LINE_AA)
    cv2.rectangle(view, (0, 0), (640, 26), (255, 255, 255), -1)
    cv2.putText(view, text + "   space save   r redo", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    while True:
        cv2.imshow(WIN, cv2.resize(view, (1280, 960)))
        k = cv2.waitKey(30) & 0xFF
        if k == ord(" "):
            return True
        if k == ord("r"):
            return False
        if k in (ord("q"), 27):
            raise SystemExit("quit; nothing saved")


def save_piece(geo, full, mask, c, name, phrase, photo=None):
    """Map an object's outline and pixels onto the table plane (PPM px per mm, yaw 0 = as photographed)
    and save layouts/objects/<name>.png and <name>.json."""
    m = cv2.moments(mask)
    uc, vc = m["m10"] / m["m00"], m["m01"] / m["m00"]
    qc = geo.to_mm((uc, vc))
    pts_mm = np.array([geo.to_mm(p[0]) for p in c])
    size = float(np.max(np.linalg.norm(pts_mm - qc, axis=1))) * 2  # widest extent, mm
    S = int(np.ceil(size * PPM * 1.1)) | 1
    A = np.eye(3)
    A[:2, :2] = np.eye(2) / PPM
    A[:2, 2] = qc - np.array([S / 2, S / 2]) / PPM
    M = np.linalg.inv(geo.Hinv @ A)  # image -> patch
    rgb = cv2.warpPerspective(full, M, (S, S), flags=cv2.INTER_LINEAR)
    alpha = cv2.warpPerspective(mask, M, (S, S), flags=cv2.INTER_LINEAR)
    os.makedirs(OUT, exist_ok=True)
    cv2.imwrite(f"{OUT}/{name}.png", np.dstack([rgb, alpha]))
    w, h = cv2.minAreaRect(pts_mm.astype(np.float32))[1]
    meta = {"name": name, "kind": "piece", "phrase": phrase, "ppm": PPM, "patch_px": S,
            "extent_mm": round(size, 1), "box_mm": [round(float(w), 1), round(float(h), 1)],
            "captured_at_mm": [round(float(x), 1) for x in qc], "captured": time.strftime("%Y-%m-%d %H:%M")}
    if photo:
        meta["photo"] = photo
    json.dump(meta, open(f"{OUT}/{name}.json", "w"), indent=1)
    print(f"saved {OUT}/{name}.png ({meta['box_mm'][0]:.0f} x {meta['box_mm'][1]:.0f} mm)")
    return meta


def piece(args, geo, cap):
    q0, (u0, v0) = spot_mid(geo)
    def cross(v):
        cv2.drawMarker(v, (int(u0), int(v0)), (255, 90, 0), cv2.MARKER_CROSS, 30, 2)
    while True:
        empty = grab(cap, "1/2  clear the spot under the cross, then space", cross)
        full = grab(cap, f"2/2  put {args.phrase} on the cross, then space", cross)
        mask, c = change_mask(empty, full, (u0, v0), 90)
        if mask is None:
            print("nothing changed near the cross; again")
            continue
        if confirm(full, c, f"outline of {args.phrase}"):
            break
    save_piece(geo, full, mask, c, args.name, args.phrase)
    cv2.imwrite(f"{OUT}/{args.name}_photo.jpg", full)


def container(args, geo, cap):
    u0, v0 = LY.CONTAINER_PX[args.mark]
    old = LY.NAMES[args.mark]
    def ring(v):
        cv2.circle(v, (u0, v0), 6, (255, 90, 0), 2)
    while True:
        empty = grab(cap, f"1/2  take {old} off its mark, then space", ring)
        full = grab(cap, f"2/2  put {args.phrase} on that mark, then space", ring)
        mask, c = change_mask(empty, full, (u0, v0), 110)
        if mask is None or len(c) < 5:
            print("nothing changed near the mark; again")
            continue
        if confirm(full, c, f"outline of {args.phrase}"):
            break
    (uc, vc), (da, db), ang = cv2.fitEllipse(c)
    os.makedirs(OUT, exist_ok=True)
    cv2.imwrite(f"{OUT}/{args.name}_empty.jpg", empty, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(f"{OUT}/{args.name}_scene.jpg", full, [cv2.IMWRITE_JPEG_QUALITY, 95])
    meta = {"name": args.name, "kind": "container", "phrase": args.phrase, "mark": args.mark,
            "rim": [round(uc, 1), round(vc, 1), round(da / 2, 1), round(db / 2, 1)], "rim_angle_deg": round(ang, 1),
            "captured": time.strftime("%Y-%m-%d %H:%M")}
    json.dump(meta, open(f"{OUT}/{args.name}.json", "w"), indent=1)
    print(f"saved {OUT}/{args.name}.json (rim centre {uc:.0f}, {vc:.0f}; it replaces {old} on its mark)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["piece", "container"])
    ap.add_argument("name", help="short id, letters, digits and _ (e.g. eraser)")
    ap.add_argument("phrase", help='how the instruction names it, e.g. "the eraser"')
    ap.add_argument("--mark", choices=list(LY.CONTAINER_PX), help="container: the mark it sits on")
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()
    assert args.name.replace("_", "").isalnum(), "name: letters, digits and _ only"
    assert args.phrase.startswith("the "), 'phrase starts with "the "'
    assert args.kind == "piece" or args.mark, "a container needs --mark"
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    geo = LY.Geometry(LY.CALIB, LY.BASE)
    cap = open_camera(args.camera)
    try:
        (piece if args.kind == "piece" else container)(args, geo, cap)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
