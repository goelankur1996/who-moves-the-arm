"""Blind re-score of the scored trials (PREREG, Scoring: "scene videos renamed to random ids and
scored a day later without the arm label"). Three steps:

    python scripts/blind_rescore.py --prepare   # once: blinded copies of the scene videos
    python scripts/blind_rescore.py             # score them, in a shuffled order (resumable)
    python scripts/blind_rescore.py --reveal    # after all are scored: compare with the live scores

Blinding. Every scene video gets a random id and is re-encoded the same way, so the files look
alike. The C and C-ACT videos show the rings the policy saw; B's do not, which would give B away,
so B's copy gets the same two rings that C's trial of the same layout received (same drawing
function). What still cannot be hidden: how each arm moves. The id-to-trial key is written to
runs/blind/key.json; do not open it before --reveal. Nothing here changes results/trials.csv.

Scoring uses the runner's own screens (progress 0-4, then what went wrong). While a video plays:
space pause/play, f speed 1x/2x/4x, j back 3 s, l forward 3 s, r restart, s score now, q quit.
Scores go to results/blind_scores.csv (blind id only).
"""
import argparse
import csv
import json
import random
import secrets
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_c import marks as M  # noqa: E402
import run_trials as RT  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
BLIND = REPO / "runs" / "blind"
KEY, ORDER = BLIND / "key.json", BLIND / "order.json"
SCORES = REPO / "results" / "blind_scores.csv"
OUT = REPO / "results" / "blind_rescore.csv"
SCORE_FIELDS = ["blind_id", "progress", "success", "reason", "note", "scored_at"]


def scored_rows():
    return [r for r in csv.DictReader(open(RT.RESULTS)) if r["kind"] == "scored" and r["void"] != "True"]


def prepare():
    assert not KEY.exists(), f"{KEY} exists: already prepared; stop"
    rows = scored_rows()
    marks = {}  # layout -> the rings C's trial received (used to draw B's copy)
    for r in rows:
        if r["arm"] == "C" and r["marks_grasp"]:
            marks[r["layout_id"]] = {"grasp": json.loads(r["marks_grasp"]), "release": json.loads(r["marks_release"])}
    BLIND.mkdir(parents=True, exist_ok=True)
    key, order = {}, []
    random.shuffle(rows)
    for i, r in enumerate(rows):
        bid = secrets.token_hex(3)
        while bid in key:
            bid = secrets.token_hex(3)
        src = REPO / "runs" / r["trial_id"] / "scene.mp4"
        draw = marks[r["layout_id"]] if r["arm"] == "B" else None
        cap = cv2.VideoCapture(str(src))
        out = cv2.VideoWriter(str(BLIND / f"{bid}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), RT.FPS, (M.W, M.H))
        n = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if draw is not None:
                bgr = cv2.cvtColor(M.draw(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), draw), cv2.COLOR_RGB2BGR)
            out.write(bgr)
            n += 1
        cap.release(); out.release()
        assert n > 0, f"{src}: no frames; stop"
        key[bid] = r["trial_id"]
        order.append({"blind_id": bid, "instruction": r["instruction"], "layout_id": r["layout_id"]})
        print(f"  {i + 1}/{len(rows)} prepared", end="\r", flush=True)
    json.dump(key, open(KEY, "w"), indent=1)
    json.dump(order, open(ORDER, "w"), indent=1)
    print(f"\n{len(order)} blinded videos in {BLIND.relative_to(REPO)}; do not open key.json before --reveal")


def done_ids():
    return {r["blind_id"] for r in csv.DictReader(open(SCORES))} if SCORES.exists() else set()


def save(row):
    new = not SCORES.exists()
    with open(SCORES, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SCORE_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def play(win, item, k, n):
    """Plays one blinded video. Returns ('score', last frame) or ('quit', None)."""
    cap = cv2.VideoCapture(str(BLIND / f"{item['blind_id']}.mp4"))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    speeds, si, paused, frame, last = [1, 2, 4], 0, False, None, None
    head = f"blind {item['blind_id']}  |  {k} of {n}"
    while True:
        if not paused:
            for _ in range(speeds[si]):
                ok, bgr = cap.read()
                if not ok:
                    paused = True
                    break
                frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                last = frame
        pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        lines = [(t, 0.6, RT.BLACK, 1) for t in RT.wrap(item["instruction"], 30)]
        lines += [("", 0.4, RT.GREY, 1), (f"{pos / RT.FPS:5.1f} s of {total / RT.FPS:.1f} s   {speeds[si]}x"
                                           + ("   paused" if paused else ""), 0.55, RT.GREY, 1)]
        p = win.panel(head, "Watch, then score", lines=lines,
                      footer="space play  f speed  j/l -/+3s  r restart  s score  q quit")
        key = win.show(frame if frame is not None else last, p, int(1000 / RT.FPS)) & 0xFF
        if key == ord(" "):
            paused = not paused
        elif key == ord("f"):
            si = (si + 1) % len(speeds)
        elif key in (ord("j"), ord("l"), ord("r")):
            to = 0 if key == ord("r") else max(0, min(total - 1, pos + (-3 if key == ord("j") else 3) * RT.FPS))
            cap.set(cv2.CAP_PROP_POS_FRAMES, to)
            ok, bgr = cap.read()
            if ok:
                frame = last = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        elif key == ord("s"):
            cap.release()
            return "score", last, head
        elif key == ord("q"):
            cap.release()
            return "quit", None, head


def score_all():
    assert ORDER.exists(), "run --prepare first"
    order = json.load(open(ORDER))
    done = done_ids()
    todo = [x for x in order if x["blind_id"] not in done]
    print(f"blind re-score: {len(order)} videos, {len(done)} scored, {len(todo)} to go")
    win = RT.Window(1.4)
    try:
        for x in todo:
            what, last, head = play(win, x, len(done_ids()) + 1, len(order))
            if what == "quit":
                break
            prog, reason, note = RT.score(win, head, last, {})
            save({"blind_id": x["blind_id"], "progress": prog, "success": prog == 4, "reason": reason, "note": note,
                  "scored_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    finally:
        cv2.destroyAllWindows()
    print(f"{len(done_ids())} of {len(order)} scored ({SCORES.relative_to(REPO)})")


def reveal():
    key, order = json.load(open(KEY)), json.load(open(ORDER))
    blind = {r["blind_id"]: r for r in csv.DictReader(open(SCORES))}
    assert len(blind) == len(order), f"only {len(blind)} of {len(order)} scored; finish first"
    live = {r["trial_id"]: r for r in scored_rows()}
    rows, dis = [], []
    for bid, tid in key.items():
        lv, bl = live[tid], blind[bid]
        row = {"trial_id": tid, "blind_id": bid, "arm": lv["arm"], "layout_id": lv["layout_id"],
               "condition": lv["condition"], "live_progress": lv["progress"], "blind_progress": bl["progress"],
               "live_success": lv["success"], "blind_success": bl["success"],
               "success_agrees": lv["success"] == bl["success"], "progress_agrees": lv["progress"] == bl["progress"]}
        rows.append(row)
        if not row["success_agrees"] or not row["progress_agrees"]:
            dis.append(row)
    rows.sort(key=lambda r: r["trial_id"])
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    ns = sum(r["success_agrees"] for r in rows); npg = sum(r["progress_agrees"] for r in rows)
    print(f"success agrees in {ns}/{len(rows)}, progress agrees in {npg}/{len(rows)}; table: {OUT.relative_to(REPO)}")
    for r in dis:
        print(f"  disagree: {r['trial_id']} (blind {r['blind_id']}): live {r['live_progress']}, blind {r['blind_progress']}"
              " -> resolve from runs/<trial_id>/wrist.mp4")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--prepare", action="store_true")
    g.add_argument("--reveal", action="store_true")
    a = ap.parse_args()
    prepare() if a.prepare else reveal() if a.reveal else score_all()
