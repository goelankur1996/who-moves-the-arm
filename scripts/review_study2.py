"""Rewatch and re-answer the Study 2 trials that need it (list agreed 8 Dec), one at a time.

    python scripts/review_study2.py          # resumable; answers go to runs/review_study2.json

For each item a window plays the trial's scene and wrist videos side by side, with the question on
top.  space pause/play   j / l  back / forward 3 s   f speed 1x/2x/4x   r restart   q close the video
Then the questions come up here in the terminal. Nothing in results/ is changed by this script:
Claude applies the answers to results/trials.csv afterwards, each with a note.
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "runs" / "review_study2.json"
FIRST = [("asked", "the one asked for"), ("other", "another object"), ("none", "none: never went for any object")]
PROGRESS = ["0 nothing: never got near the asked piece", "1 reached: within ~3 cm of it", "2 holding: lifted in the gripper",
            "3 over the asked container", "4 inside = success"]
FROZE, TIMEOUT, OTHER = ("froze", "froze or wandered"), ("timeout", "ran out of time"), ("other", "other (say what in the note)")
REASONS = {0: [("wrong_piece", "went for the wrong piece"), ("missed", "missed it: went near it, not within 3 cm"), FROZE, TIMEOUT, OTHER],
           1: [("grasp", "grasp failed"), FROZE, TIMEOUT, OTHER],
           2: [("dropped", "dropped it before the container"), ("wrong_container", "wrong container"), FROZE, TIMEOUT, OTHER],
           3: [("released_outside", "released outside"), ("rim", "dropped on the rim / bounced out"), FROZE, TIMEOUT, OTHER]}

# (key, trial(s) to show, what to ask)
ITEMS = [
    ("C-Q G1-10 void", ["study2_C-Q_G1-10_ck14k_1", "study2_C-Q_G1-10_ck14k_2"], "void_then_score"),
    ("B G1-12", ["study2_B_G1-12_ck10k_1"], "score"),
    ("C-Q G1-12", ["study2_C-Q_G1-12_ck14k_1"], "score"),
    ("B G1-08", ["study2_B_G1-08_ck10k_1"], "score"),
    ("B G1-10", ["study2_B_G1-10_ck10k_1"], "score"),
    ("B G2-04", ["study2_B_G2-04_ck10k_1"], "score"),
    ("B G2-15", ["study2_B_G2-15_ck10k_1"], "score"),
    ("B G2-06 attempt 2", ["study2_B_G2-06_ck10k_2"], "score"),
    ("B G2-10 void", ["study2_B_G2-10_ck10k_1", "study2_B_G2-10_ck10k_2"], "void_then_score"),
    ("B G1-13 void", ["study2_B_G1-13_ck10k_1", "study2_B_G1-13_ck10k_2"], "void_then_score"),
    ("B G2-06 void", ["study2_B_G2-06_ck10k_1", "study2_B_G2-06_ck10k_2"], "void_then_score"),
    ("C-Q G1-07 note", ["study2_C-Q_G1-07_ck14k_1"], "confirm_note:(added after the trial) Went for the black cap first and reached it, "
     "pushed it away, tried to reach it several times; then picked up a wrong object and put it in the mug."),
    ("C-Q G1-14 void", ["study2_C-Q_G1-14_ck14k_1"], "confirm_note:voided: gripper opened over the pink tumbler, cylinder stuck "
     "to a finger (hardware). Qwen's blue ring was on the mug (wrong container), but the arm went to the tumbler anyway."),
]


def play(tid, title):
    run = REPO / "runs" / tid
    sc, wr = cv2.VideoCapture(str(run / "scene.mp4")), cv2.VideoCapture(str(run / "wrist.mp4"))
    if not sc.isOpened():
        print(f"  (no video for {tid})")
        return
    n = int(sc.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = sc.get(cv2.CAP_PROP_FPS) or 30
    speeds, si, paused, i = [1, 2, 4], 0, False, 0
    frame = None
    while True:
        if not paused or frame is None:
            sc.set(cv2.CAP_PROP_POS_FRAMES, i)
            wr.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, s = sc.read()
            okw, w = wr.read()
            if not ok:
                i, paused = max(0, n - 1), True
                sc.set(cv2.CAP_PROP_POS_FRAMES, i)
                ok, s = sc.read()
                okw, w = wr.read()
            w = w if okw else np.zeros_like(s)
            frame = np.hstack([s, cv2.resize(w, (s.shape[1], s.shape[0]))])
            bar = np.full((60, frame.shape[1], 3), 255, np.uint8)
            cv2.putText(bar, title[:110], (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 1, cv2.LINE_AA)
            cv2.putText(bar, f"{tid}  {i / fps:5.1f}/{n / fps:.1f} s  x{speeds[si]}{'  PAUSED' if paused else ''}   "
                        "space j l f r, q when done", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 90, 90), 1, cv2.LINE_AA)
            cv2.imshow("review", np.vstack([bar, frame]))
            if not paused:
                i = min(n - 1, i + speeds[si] * 2)  # every other frame: smooth enough, keeps up at 4x
        k = cv2.waitKey(int(2000 / fps)) & 0xFF
        if k in (ord("q"), 13, 27):
            break
        if k == ord(" "):
            paused, frame = not paused, None
        elif k == ord("j"):
            i, frame = max(0, i - int(3 * fps)), None
        elif k == ord("l"):
            i, frame = min(n - 1, i + int(3 * fps)), None
        elif k == ord("f"):
            si = (si + 1) % 3
        elif k == ord("r"):
            i, frame = 0, None
    sc.release(); wr.release()
    cv2.destroyWindow("review")
    cv2.waitKey(1)


def pick(prompt, opts):
    for k, (_, label) in enumerate(opts, 1):
        print(f"    {k}  {label}")
    while True:
        a = input(f"  {prompt} [1-{len(opts)}]: ").strip()
        if a.isdigit() and 1 <= int(a) <= len(opts):
            return opts[int(a) - 1][0]


def score():
    first = pick("What did it go for FIRST?", FIRST)
    while True:
        print("    " + "\n    ".join(PROGRESS))
        p = input("  How far did it get with the asked piece? [0-4]: ").strip()
        if p in list("01234"):
            p = int(p)
            break
    reason = "" if p == 4 else pick("What went wrong?", REASONS[p])
    note = input("  Note (what you saw; needed for 'other', else Enter): ").strip()
    while reason == "other" and not note:
        note = input("  'Other' needs a note: ").strip()
    return {"first_choice": first, "progress": p, "reason": reason, "note": note}


def main():
    rows = {r["trial_id"]: r for r in csv.DictReader(open(REPO / "results" / "trials.csv"))}
    done = json.load(open(OUT)) if OUT.exists() else {}
    for key, tids, kind in ITEMS:
        if key in done:
            continue
        print("\n" + "=" * 90 + f"\n{key}: {rows.get(tids[-1], {}).get('instruction', '')}")
        for t in tids:
            r = rows.get(t, {})
            print(f"  now recorded  {t}: void={r.get('void')} first={r.get('first_choice')} progress={r.get('progress')} "
                  f"reason={r.get('reason')} note={r.get('note', '')[:70]!r}")
        ans = {}
        if kind == "score":
            print("  Question: rewatch and score it again from the video.")
            play(tids[0], f"{key}: rescore. {rows[tids[0]]['instruction']}")
            ans[tids[0]] = score()
        elif kind == "void_then_score":
            print("  Question: why was the first attempt voided? Was it a setup or hardware problem (not the arm's decision)?")
            play(tids[0], f"{key}: attempt 1 (voided). Why? {rows[tids[0]]['instruction']}")
            why = input("  Why was attempt 1 voided? ").strip()
            setup = input("  Was that a setup or hardware problem? [y/n]: ").strip().lower().startswith("y")
            ans[tids[0]] = {"void_reason": why, "setup_problem": setup}
            if not setup:
                print("  Then attempt 1 is the trial that counts. Score attempt 1:")
                ans[tids[0]].update(score())
            if kind == "void_then_score" and len(tids) > 1 and key.startswith("C-Q G1-10"):
                print("  Now attempt 2: what did it go for, and the missing note.")
                play(tids[1], f"{key}: attempt 2 (scored). {rows[tids[1]]['instruction']}")
                ans[tids[1]] = score()
        else:  # confirm_note:<text>
            text = kind.split(":", 1)[1]
            print(f"  Note to add:\n    {text}")
            if input("  Watch the video first? [y/n]: ").strip().lower().startswith("y"):
                play(tids[0], f"{key}: check the note. {rows[tids[0]]['instruction']}")
            alt = input("  Enter to keep this note, or type a replacement: ").strip()
            ans[tids[0]] = {"note": alt or text}
        done[key] = ans
        json.dump(done, open(OUT, "w"), indent=1)
        print(f"  saved ({len(done)}/{len(ITEMS)})")
    print(f"\nAll {len(ITEMS)} done: {OUT.relative_to(REPO)}. Tell Claude.")


if __name__ == "__main__":
    main()
