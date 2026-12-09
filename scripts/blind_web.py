"""Blind re-score on the web (phone or laptop), one trial at a time, whenever convenient.

Same blinding as scripts/blind_rescore.py (PREREG, Scoring), for all four arms (B, C, C-ACT, C-Q):
every scored trial gets a random id and the same re-encoding; B's scene video gets the two rings
C's trial of the same layout received (same drawing function), so every video shows rings. What
still cannot be hidden: how each arm moves. The id-to-trial key is runs/blind_web/key.json, which is
never published; do not open it before the reveal.

    python3 scripts/blind_web.py prepare   # ids, order, key.json (never published), items.json
    python3 scripts/blind_web.py encode    # repeat until 'all done': v/<id>.mp4, f/<id>.jpg
    python3 scripts/blind_web.py reveal scores.json   # after scoring: results/blind_rescore.csv
    add --study2 to any step for Study 2 (B and C-Q; runs/blind_web_s2/, results/blind_rescore_study2.csv)
    add --study3 for Study 3 (B-R and C-0; runs/blind_web_s3/, results/blind_rescore_study3.csv)

Each video: the scene camera (480x360, as the policy saw it) above the wrist camera (320x240),
12 fps, H.264. f/<id>.jpg is the last scene frame at full size, for judging where the piece ended.
"""
import csv
import json
import random
import secrets
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from arm_c import marks as M  # noqa: E402

# Study 1 (default) and Study 2 (--study2). B's copies get the rings of the ringed arm on the same layout.
SETS = {
    "study1": {"out": "blind_web", "kind": "scored", "arms": ("B", "C", "C-ACT", "C-Q"), "ring_arm": "C",
               # E3-03 / C-Q: attempt 1 voided (sticky fingers), attempt 2 scored (agreed 8 Dec); attempt 3 not to run
               "override": {("E3-03", "C-Q"): "scored_C-Q_E3-03_ck14k_2"}},
    "study2": {"out": "blind_web_s2", "kind": "study2", "arms": ("B", "C-Q"), "ring_arm": "C-Q", "override": {}},
    # Study 3: C-0's copies get B-R's frozen rings (the same rings C-Q had), so every video shows rings
    "study3": {"out": "blind_web_s3", "kind": "study3", "arms": ("B-R", "C-0"), "ring_arm": "B-R", "plain_arm": "C-0",
               "override": {}},
}
CFG = SETS["study3" if "--study3" in sys.argv else "study2" if "--study2" in sys.argv else "study1"]
OUT = REPO / "runs" / CFG["out"]
ARMS = CFG["arms"]
SCORED_ATTEMPT = CFG["override"]
FPS_OUT, STEP = 12, None


def trials():
    rows = list(csv.DictReader(open(REPO / "results" / "trials.csv")))
    by_id = {r["trial_id"]: r for r in rows}
    pick = {}
    for r in rows:
        if r["kind"] != CFG["kind"] or r["arm"] not in ARMS or not r.get("model_repo", "").endswith("_r2"):
            continue
        k = (r["layout_id"], r["arm"])
        if k in SCORED_ATTEMPT:
            pick[k] = by_id[SCORED_ATTEMPT[k]]
        elif r["void"] != "True":
            assert k not in pick, f"two scored trials for {k}"
            pick[k] = r
    return pick


def encode(r, rings, dst_mp4, dst_jpg):
    run = REPO / "runs" / r["trial_id"]
    sc, wr = cv2.VideoCapture(str(run / "scene.mp4")), cv2.VideoCapture(str(run / "wrist.mp4"))
    fps = sc.get(cv2.CAP_PROP_FPS) or 30
    keep_every = max(1, round(fps / FPS_OUT))
    ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                           "-s", "480x600", "-r", str(FPS_OUT), "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                           "-crf", "31", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst_mp4)],
                          stdin=subprocess.PIPE)
    i, last, wlast = 0, None, np.zeros((480, 640, 3), np.uint8)
    while True:
        ok, s = sc.read()
        if not ok:
            break
        okw, w = wr.read()
        if okw:
            wlast = w
        if rings is not None:
            s = cv2.cvtColor(M.draw(cv2.cvtColor(s, cv2.COLOR_BGR2RGB), rings), cv2.COLOR_RGB2BGR)
        last = s
        if i % keep_every == 0:
            frame = np.zeros((600, 480, 3), np.uint8)
            frame[:360] = cv2.resize(s, (480, 360), interpolation=cv2.INTER_AREA)
            frame[360:, 80:400] = cv2.resize(wlast, (320, 240), interpolation=cv2.INTER_AREA)
            ff.stdin.write(frame.tobytes())
        i += 1
    ff.stdin.close()
    assert ff.wait() == 0 and last is not None, f"{run}: encoding failed"
    cv2.imwrite(str(dst_jpg), last, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return round(i / fps, 1)


def prepare():
    """Once: draw the ids and the shuffled order, write key.json (never published) and the plan."""
    assert not (OUT / "key.json").exists(), "already prepared; stop"
    items = list(trials().values())
    random.shuffle(items)
    key, plan = {}, []
    for r in items:
        bid = secrets.token_hex(3)
        while bid in key:
            bid = secrets.token_hex(3)
        key[bid] = r["trial_id"]
        plan.append({"id": bid, "instruction": r["instruction"]})
    (OUT / "v").mkdir(parents=True, exist_ok=True)
    (OUT / "f").mkdir(parents=True, exist_ok=True)
    json.dump(key, open(OUT / "key.json", "w"), indent=1)
    json.dump(plan, open(OUT / "items.json", "w"), indent=1)
    print(f"planned {len(plan)} trials; now run: encode (repeat until it says all done)")


def encode_some(budget_s=140):
    """Encode videos not yet done, until about budget_s seconds have passed (resumable)."""
    import time
    t0 = time.time()
    key = json.load(open(OUT / "key.json"))
    plan = json.load(open(OUT / "items.json"))
    live = {r["trial_id"]: r for r in csv.DictReader(open(REPO / "results" / "trials.csv"))}
    pick = trials()
    rings = {L: {"grasp": json.loads(r["marks_grasp"]), "release": json.loads(r["marks_release"])}
             for (L, a), r in pick.items() if a == CFG["ring_arm"]}
    for it in plan:
        if "seconds" in it:
            continue
        if time.time() - t0 > budget_s:
            break
        r = live[key[it["id"]]]
        tmp = OUT / "v" / f"{it['id']}.part.mp4"
        it["seconds"] = encode(r, rings[r["layout_id"]] if r["arm"] == CFG.get("plain_arm", "B") else None, tmp, OUT / "f" / f"{it['id']}.jpg")
        tmp.rename(OUT / "v" / f"{it['id']}.mp4")
        json.dump(plan, open(OUT / "items.json", "w"), indent=1)
    done = sum("seconds" in i for i in plan)
    print(f"{done}/{len(plan)} encoded" + ("; all done" if done == len(plan) else ""))


def reveal(scores_path):
    key = json.load(open(OUT / "key.json"))
    scores = json.load(open(scores_path))  # {blind id: {"progress": 0-4, "reason": ..., "note": ...}}
    live = {r["trial_id"]: r for r in csv.DictReader(open(REPO / "results" / "trials.csv"))}
    rows = []
    for bid, tid in key.items():
        s, r = scores.get(bid, {}), live[tid]
        rows.append({"blind_id": bid, "trial_id": tid, "arm": r["arm"], "layout_id": r["layout_id"],
                     "condition": r["condition"], "live_first": r.get("first_choice", ""), "blind_first": s.get("first", ""),
                     "live_progress": r["progress"], "live_reason": r["reason"],
                     "blind_progress": s.get("progress", ""), "blind_reason": s.get("reason", ""),
                     "blind_note": s.get("note", ""), "blind_success": s.get("progress") == 4 if s else ""})
    dst = REPO / "results" / {"study2": "blind_rescore_study2.csv", "study3": "blind_rescore_study3.csv"}.get(CFG["kind"], "blind_rescore.csv")
    with open(dst, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"wrote {dst.relative_to(REPO)}: {sum(1 for r in rows if r['blind_progress'] != '')}/{len(rows)} scored")


if __name__ == "__main__":
    {"prepare": lambda: prepare(), "encode": lambda: encode_some(), "reveal": lambda: reveal(sys.argv[2])}[sys.argv[1]]()
