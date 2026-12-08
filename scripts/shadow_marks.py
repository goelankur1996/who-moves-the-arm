"""Claude's marks as a shadow check on C-Q's (Study 2 and its pilot): would Claude have circled the
right object and container where Qwen3-VL-2B did not? No robot, nothing drawn, nothing changes a trial.

    python scripts/shadow_marks.py --kind dev --layouts P-11,P-12,P-21,P-22,P-31,P-32   # the pilot
    python scripts/shadow_marks.py --kind study2                                       # Study 2

For every C-Q trial of those layouts (void trials skipped), the trial's own first scene frame
(runs/<trial>/frame0.jpg, before any ring was drawn) goes to Claude with the trial's instruction,
exactly as arm C's marks (arm_c.marks.get_marks: same model, prompt, retries). The answer is kept in
runs/<trial>/claude_shadow.json, so a second run makes no new call. Both supervisors' points are then
scored against the layout:
  piece:     right = the nearest layout piece to the point is the target; in_ring = within 22 px of it
  container: right = the nearest container (on its mark, or the new one's rim) is the asked one;
             in_ring = within 34 px of its rim centre
Positions are the layout's (where the ghost asked the pieces to be), as in scripts/point_bench.py.
Writes results/shadow_marks_<kind>.csv and prints a summary per condition.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from arm_c import marks as M  # noqa: E402
from ghost import RIMS  # noqa: E402

RADIUS = {"grasp": 22, "release": 34}
LAYOUT_FILES = ["layouts/layouts.json", "layouts/smoke.json", "layouts/pilot.json", "layouts/study2.json"]


def layouts():
    out = {}
    for f in LAYOUT_FILES:
        p = REPO / f
        if p.exists():
            out.update({L["layout_id"]: L for L in json.load(open(p))["layouts"]})
    return out


def judge(L, grasp, release):
    """(piece_right, piece_px, piece_in_ring, cont_right, cont_px, cont_in_ring); None entries when no point."""
    res = {}
    if grasp:
        d = [(math.dist(grasp, p["pixel"]), p["role"] == "target") for p in L["pieces"]]
        near = min(d)
        tgt = min(x for x, t in d if t)
        res.update(piece_right=near[1], piece_px=round(tgt, 1), piece_in_ring=tgt <= RADIUS["grasp"])
    if release:
        rims = {k: v[:2] for k, v in L.get("rims", RIMS).items()}
        d = {k: math.dist(release, uv) for k, uv in rims.items()}
        res.update(cont_right=min(d, key=d.get) == L["container"], cont_px=round(d[L["container"]], 1),
                   cont_in_ring=d[L["container"]] <= RADIUS["release"])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, help="dev (the pilot) or study2")
    ap.add_argument("--layouts", help="comma-separated ids (needed with --kind dev)")
    args = ap.parse_args()
    want = set(args.layouts.split(",")) if args.layouts else None
    Ls = layouts()
    rows = [r for r in csv.DictReader(open(REPO / "results" / "trials.csv"))
            if r["kind"] == args.kind and r["arm"] == "C-Q" and r["void"] != "True"
            and (want is None or r["layout_id"] in want)]
    assert rows, "no C-Q trials found for that kind / those layouts"
    api, out = None, []
    for r in rows:
        L, run = Ls[r["layout_id"]], REPO / "runs" / r["trial_id"]
        cache = run / "claude_shadow.json"
        if cache.exists():
            cm = json.load(open(cache))
        else:
            api = api or M.client()
            rgb = cv2.cvtColor(cv2.imread(str(run / "frame0.jpg")), cv2.COLOR_BGR2RGB)
            try:
                cm = M.get_marks(rgb, r["instruction"], api)
            except M.NoMarks as e:
                cm = {"grasp": None, "release": None, "error": str(e)[:300]}
            json.dump(cm, open(cache, "w"), indent=1, default=str)
        qg = json.loads(r["marks_grasp"]) if r["marks_grasp"] else None
        qr = json.loads(r["marks_release"]) if r["marks_release"] else None
        for who, g, rel in (("qwen", qg, qr), ("claude", cm.get("grasp"), cm.get("release"))):
            out.append({"trial_id": r["trial_id"], "layout_id": r["layout_id"], "condition": L["condition"],
                        "instruction": r["instruction"], "supervisor": who, "grasp": g, "release": rel,
                        "arm_progress": r["progress"], "arm_reason": r["reason"], **judge(L, g, rel)})
        print(f"  {r['layout_id']}: done", flush=True)
    dst = REPO / "results" / f"shadow_marks_{args.kind}.csv"
    fields = ["trial_id", "layout_id", "condition", "instruction", "supervisor", "grasp", "release",
              "piece_right", "piece_px", "piece_in_ring", "cont_right", "cont_px", "cont_in_ring", "arm_progress", "arm_reason"]
    with open(dst, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows({k: o.get(k, "") for k in fields} for o in out)
    print(f"\n{'cond':5s} {'who':7s} {'n':>3s} {'right piece':>12s} {'right cont.':>12s}")
    for cond in sorted({o["condition"] for o in out}):
        for who in ("qwen", "claude"):
            s = [o for o in out if o["condition"] == cond and o["supervisor"] == who]
            rp = sum(bool(o.get("piece_right")) for o in s)
            rc = sum(bool(o.get("cont_right")) for o in s)
            print(f"{cond:5s} {who:7s} {len(s):3d} {rp:>7d}/{len(s):<4d} {rc:>7d}/{len(s):<4d}")
    print(f"table: {dst.relative_to(REPO)}")


if __name__ == "__main__":
    main()
