"""Automatic first choice: which object the gripper went for first, from the joint log alone.

No human judgement and no video. For every scored trial of the chosen kinds:
  1. the logged joint angles (runs/<trial>/steps.jsonl, 30 Hz) give the grasp centre (the point midway
     between the open jaws, as arm A used it) through the SO-101 URDF;
  2. each piece's starting position comes from its layout pixel, mapped to the table by calibration v2's
     image-to-table homography (the same frame the URDF positions are in);
  3. the first approach is the first tick at which the grasp centre is below HEIGHT mm above the table
     and within RADIUS mm (horizontally) of a piece. That piece is the first choice: "asked" if it is the
     layout's target, "other" if not. No such tick: "none".
The first gripper closure is reported too, for comparison.

    python scripts/auto_first_choice.py                       # kinds study2 and study3 -> results/auto_first_choice.csv
    python scripts/auto_first_choice.py --kinds study2 --height 50 --radius 45

HEIGHT and RADIUS were fixed before comparison with any score. Check against the live scores of the 120
Study 2 and Study 3 trials (9 Dec): the approach rule agrees on 93 of 120 (kappa 0.66; on right / not
right 81%, kappa 0.59); it often fires early, when the open jaws pass within 45 mm of a piece on the way to
another. The first-closure rule (column auto_first_closure, defined after the approach rule, also before
any comparison) agrees on 98 of 120 (kappa 0.72; right / not right 85%, kappa 0.69).
"""
import argparse
import csv
import json
import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
TIP = "gripper_frame_link"
OPEN_GAP_MM, OPEN_READING = 86.0, 44.7   # jaw gap at the 0-100 gripper reading 44.7 (arm_a/rig.py, 26 Nov)
HEIGHT_MM, RADIUS_MM = 50.0, 45.0        # approach: grasp centre this low over the table and this near a piece
REACH_LIFT = -80.0                       # shoulder_lift above this = the arm has left its rest pose


def rpy_matrix(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def axis_angle(axis, a):
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


class Chain:
    """Forward kinematics of the URDF chain from its root to TIP (numpy only, no meshes needed)."""

    def __init__(self, urdf):
        joints = {}
        for j in ET.parse(urdf).getroot().findall("joint"):
            o = j.find("origin")
            xyz = [float(v) for v in (o.get("xyz", "0 0 0").split() if o is not None else "0 0 0".split())]
            rpy = [float(v) for v in (o.get("rpy", "0 0 0").split() if o is not None else "0 0 0".split())]
            ax = j.find("axis")
            joints[j.find("child").get("link")] = dict(
                name=j.get("name"), type=j.get("type"), parent=j.find("parent").get("link"),
                T=np.block([[rpy_matrix(*rpy), np.array(xyz)[:, None] * 1000.0], [np.zeros((1, 3)), np.ones((1, 1))]]),
                axis=[float(v) for v in ax.get("xyz").split()] if ax is not None else [0, 0, 1])
        chain, link = [], TIP
        while link in joints:
            chain.append(joints[link])
            link = joints[link]["parent"]
        self.chain = chain[::-1]

    def tip(self, q_deg):
        """4x4 pose of TIP in the base frame, mm; q_deg maps joint name -> degrees."""
        T = np.eye(4)
        for j in self.chain:
            T = T @ j["T"]
            if j["type"] in ("revolute", "continuous"):
                R = np.eye(4)
                R[:3, :3] = axis_angle(j["axis"], math.radians(q_deg[j["name"]]))
                T = T @ R
        return T


def grasp_centre(chain, q, gripper_reading):
    """Point midway between the jaws: the URDF tip frame is on the fixed finger, the moving jaw opens along -x."""
    gap = max(0.0, gripper_reading) / OPEN_READING * OPEN_GAP_MM
    T = chain.tip(q)
    return T[:3, 3] + T[:3, :3] @ np.array([-gap / 2.0, 0.0, 0.0])


def first_choice(chain, steps_path, pieces_xy, roles, table_z, height=HEIGHT_MM, radius=RADIUS_MM):
    """Returns (choice, t_s, piece_index, min_dist_mm, closure_piece_role)."""
    first, closure, was_open, t0 = None, None, False, None
    with open(steps_path) as fh:
        for line in fh:
            d = json.loads(line)
            st = d["state"]
            t0 = d["t"] if t0 is None else t0
            q = {k: st[f"{k}.pos"] for k in ARM_JOINTS}
            g = st["gripper.pos"]
            if q["shoulder_lift"] < REACH_LIFT:   # still at rest
                was_open = was_open or g > 20
                continue
            p = grasp_centre(chain, q, g)
            dist = np.hypot(pieces_xy[:, 0] - p[0], pieces_xy[:, 1] - p[1])
            i = int(np.argmin(dist))
            if first is None and p[2] - table_z < height and dist[i] < radius:
                first = ("asked" if roles[i] == "target" else "other", round(d["t"] - t0, 2), i, round(float(dist[i]), 1))
            a = d["action"]["gripper.pos"]
            if a > 20:
                was_open = True
            elif a < 8 and was_open and closure is None:
                closure = "asked" if roles[i] == "target" else "other"
            if first and closure:
                break
    if first is None:
        return "none", "", "", "", closure or "none"
    return (*first, closure or "none")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", default="study2,study3")
    ap.add_argument("--urdf", default=os.path.expanduser("~/SO-ARM100/Simulation/SO101/so101_new_calib.urdf"))
    ap.add_argument("--calib", default=str(REPO / "calib" / "touch_calib_v2.json"))
    ap.add_argument("--height", type=float, default=HEIGHT_MM)
    ap.add_argument("--radius", type=float, default=RADIUS_MM)
    ap.add_argument("--out", default=str(REPO / "results" / "auto_first_choice.csv"))
    ap.add_argument("--repo", default=str(REPO), help="where results/, runs/ and layouts/ are")
    args = ap.parse_args()
    repo = Path(args.repo)
    chain = Chain(args.urdf)
    cal = json.load(open(args.calib))
    H, table_z = np.array(cal["H_image_to_table_mm"]), float(np.median(np.array(cal["table_xyz_mm"])[:, 2]))
    to_table = lambda u, v: (H @ [u, v, 1.0])[:2] / (H @ [u, v, 1.0])[2]
    layouts = {L["layout_id"]: L for L in json.load(open(repo / "layouts" / "study2.json"))["layouts"]}
    kinds = args.kinds.split(",")
    rows = [r for r in csv.DictReader(open(repo / "results" / "trials.csv")) if r["kind"] in kinds and r["void"] != "True"]
    out = []
    for r in rows:
        L = layouts[r["layout_id"]]
        xy = np.array([to_table(*p["pixel"]) for p in L["pieces"]])
        roles = [p["role"] for p in L["pieces"]]
        steps = repo / "runs" / r["trial_id"] / "steps.jsonl"
        choice, t, i, dist, closure = first_choice(chain, steps, xy, roles, table_z, args.height, args.radius)
        out.append({"trial_id": r["trial_id"], "kind": r["kind"], "arm": r["arm"], "layout_id": r["layout_id"],
                    "condition": r["condition"], "auto_first_choice": choice, "auto_t_s": t,
                    "auto_piece": L["pieces"][i]["id"] if i != "" else "", "auto_dist_mm": dist,
                    "auto_first_closure": closure, "live_first_choice": r.get("first_choice", "")})
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    agree = sum(o["auto_first_choice"] == o["live_first_choice"] for o in out)
    right_auto = sum(o["auto_first_choice"] == "asked" for o in out)
    right_live = sum(o["live_first_choice"] == "asked" for o in out)
    print(f"{len(out)} trials -> {args.out}: agrees with the live score on {agree}; "
          f"right first choice {right_auto} (auto) vs {right_live} (live)")


if __name__ == "__main__":
    main()
