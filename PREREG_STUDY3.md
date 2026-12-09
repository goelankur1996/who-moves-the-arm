# Preregistration, Study 3: Does it take training with rings AND using them?

Frozen: 9 Dec 2026 10:35, at commit f866f24, before the first Study 3 trial (11:34). This line still
read "Draft" in that commit by mistake; nothing above Deviations has changed since. Later changes are
listed under Deviations.

## Question

The claim: a small executor trained on demonstrations with a supervisor's rings drawn in, and then
run with the supervisor's rings, is more useful than the same model trained and run without them.
Study 2 compared the two ends of that claim: B (trained without rings, run without) and C-Q (trained
with rings, run with Qwen3-VL-2B's rings). C-Q went for the asked object first in 27 of 30 layouts,
B in 12 (live scores). Study 2 cannot say whether that comes from the rings at test, from training on
ringed data, or from both together. Study 3 runs the two missing cells on the same 30 layouts:

| | Run without rings | Run with rings |
|---|---|---|
| **Trained without rings** | B (Study 2) | **B-R** (new) |
| **Trained with rings** | **C-0** (new) | C-Q (Study 2) |

The claim predicts that only C-Q is high: B-R and C-0 should both stay well below it.

## Arms (no retraining)

| Arm | Executor | Input | Source |
|---|---|---|---|
| B | SmolVLA, ankurcw/wmta_B_smolvla_r2, step 10000 | instruction words only | Study 2's scored trials, not rerun |
| C-Q | SmolVLA, ankurcw/wmta_C_smolvla_r2, step 14000 | words + Qwen3-VL-2B's two rings on frame 0 | Study 2's scored trials, not rerun |
| B-R | B's model and checkpoint | words + exactly the rings C-Q had on the same layout in Study 2 | new |
| C-0 | C-Q's model and checkpoint | words only, no rings drawn | new |

B-R's rings are frozen in `layouts/study3_marks.json` (`scripts/study3_marks.py`): the grasp and
release points from C-Q's scored Study 2 trial on each layout, drawn with arm C's colours, radii and
function on every scene frame, as for C-Q. No supervisor is called during Study 3. On G1-10 the saved
grasp point is Qwen's wrong one (on the tumbler, not the pink cylinder), because that is what C-Q saw;
see Analysis. Checkpoints are the ones chosen for B and C in Study 1 by the smoke-test rule
(PREREG deviation 12). Both models run on the cloud model server, as before.

## Layouts and procedure

- The 30 Study 2 layouts (`layouts/study2.json`), in the file's order, placed on the ghost outline as
  in Study 2.
- On each layout B-R and C-0 run back to back. B-R takes B's place and C-0 takes C-Q's in Study 2's
  `arm_order`, so the order alternates layout by layout as before. Pieces re-placed between trials.
- Runner and limits as Studies 1 and 2: `scripts/run_trials.py --study3 --arms B-R,C-0
  --checkpoint B-R=10000,C-0=14000 --server <host>`; start pose, 120 s, automatic end, chunk
  blending, release at the end. The model server runs `--checkpoints B-R=10000,C-0=14000`.
- One session where possible, room as in Studies 1 and 2; gripper fingers cleaned before the session.
  The powder used against sticky fingers since 8 Dec and the clay inside the pieces are not visible
  and do not change the grasp; neither is a setup change.
- If the session must stop, it resumes later with the same setup; trials already scored stand.

## Measures

As in Study 2:

- **Right choice (RC), primary:** the object the gripper went for first was the asked one (asked /
  another object / none; none counts as not right).
- **Success:** progress 4.
- Scored live in the runner, then blind re-scored from the videos with the same questions; the blind
  scores are primary, for B and C-Q too (their Study 2 blind scores).

## Hypotheses

| # | Hypothesis | Supported if | Refuted if | Trials used |
|---|---|---|---|---|
| T1 (primary) | Training with rings matters: rings help the ring-trained model more than a model trained without them | C-Q's RC exceeds B-R's by at least 25 points, and the exact one-sided McNemar test gives p < 0.05 | C-Q within 10 points of B-R, or below | all 30 layouts, paired |
| T2 (primary) | Using rings matters: the ring-trained model needs the rings at test | C-Q's RC exceeds C-0's by at least 25 points, and the exact one-sided McNemar test gives p < 0.05 | C-Q within 10 points of C-0, or below | all 30 layouts, paired |
| T3 (secondary) | The combination also turns into success | C-Q's success exceeds both B-R's and C-0's by at least 20 points | within 10 points of either, or below | all 30 layouts |

T1 and T2 are Holm-corrected across the two. **The claim is supported only if T1 and T2 are both
supported.** A result between the two thresholds is inconclusive. As in Studies 1 and 2, a difference
of 2 or fewer between the discordant counts is called a tie.

What each outcome would mean:

| B-R | C-0 | Reading |
|---|---|---|
| low (near B) | low (near B) | both training and using the rings are needed: the claim |
| high (near C-Q) | low | the rings help even a model never trained on them; training with them is not what matters |
| low | high (near C-Q) | training on ringed data made a better model by itself; the rings at test do not matter |
| high | high | either alone is enough |

## Analysis

- RC and success with Wilson 95% intervals for all four cells; exact McNemar tests on the layouts.
- Primary analysis on all 30 layouts as run (G1-10 included with its wrong saved ring). Sensitivity:
  the same tests without G1-10.
- Also reported, exploratory: B-R vs B and C-0 vs B (two-sided exact McNemar); G1 and G2 separately;
  freezing while holding the piece for 30 s or more on the "nearest" layouts, with the detector
  written in the Study 1-2 write-up (commanded gripper below 8, measured at least 6 wider, every arm
  joint within a 15-unit range over 3 s), for all four cells.
- Ring placement check, no effect on any trial: the saved rings were placed on Study 2's frame 0. After
  the session, Claude's points on each B-R frame 0 (`scripts/shadow_marks.py`, extended to B-R) show
  whether each saved ring still circles the asked piece and container. Trials where it does not stay
  in the primary analysis and are also reported without.

## Limitations stated in advance

- B and C-Q were run on 8 Dec, B-R and C-0 later. Day-to-day variation is not controlled; in Study 1
  the same policy with near-identical rings differed on 7 of 30 layouts.
- One trial per layout and arm; 30 layouts.
- B-R sees rings it was never trained on, and C-0 lacks rings it was always trained with: both are
  inputs outside their training data. That is the point of the test, not a flaw, but it means a low
  B-R or C-0 shows the combination is needed for these models, not that no other model could do
  without it.

## Re-runs and exclusions

As in Study 2: a trial is voided and run again only for a setup or hardware fault unrelated to the
arm's decisions (camera timeout, USB drop, motor overload, a sticky gripper, a piece placed wrongly,
a stray object). At most one re-run per trial; every void is logged with its reason.

## Deviations

1. **Exploratory check after the session: plain B and B with only the object ring (9 Dec 2026).**
   Added 9 Dec, after all 60 Study 3 trials and after the live results were seen; it tests no
   hypothesis. B-R froze in 24 of 30 trials, and B's model is known to sit close to not leaving its
   rest pose (PREREG deviation 12), so two arms were run as kind `dev` on six Study 2 layouts on which
   B went for the asked object in Study 2 and B-R froze in Study 3 (G1-07, G1-12, G1-13, G2-06, G2-09,
   G2-14): plain B (no rings), and B-R1 (B's model with only the magenta object ring from
   `layouts/study3_marks.json`, no container ring; arm entry and `draw_rings()` in
   `scripts/run_trials.py`). Same session setup and model server as Study 3. Result (live scores):
   plain B left its rest pose on 6 of 6 and went for the asked object on 6 of 6 (1 success); B-R1
   left it on 5 of 6 (1 success); B-R had frozen on all 6. Reading: B's model was starting normally
   that day, and it is the container ring that stops it. With 6 layouts chosen because B already
   chose right on them, this says nothing about whether the object ring helps B choose.
2. **Scoring corrections from the videos (9 Dec 2026),** before the blind re-score. B-R G2-13: first
   choice none -> other (one reach to the unringed B). C-0 G2-06: progress 2 (dropped) -> 3 (released
   outside; held at the mug's rim, then fell beside it). Notes swapped back between C-0 G1-04 and C-0
   G2-02, and notes added to B-R G1-15 and G2-09. No right-choice or success count changes. Each row
   carries a bracketed note; the file before these changes is `runs/trials_before_study3_notes_9dec.csv`.
