# Preregistration, Study 2: Can the supervisor's rings do what words cannot?

Draft written 8 Dec 2026, before the pilot and before any scored Study 2 trial. Frozen at the commit
that adds the line "Frozen:" below; later changes are listed under Deviations.

## Question

Study 1 used objects and instructions the policies were trained on, where words alone often work
(B 15/30, C 19/30, C-Q 16/30, live scores). Study 2 asks the cases where words cannot carry the
task: an object never seen in training, two identical objects told apart only by position, and a
container never seen. If a vision-language supervisor's two rings carry the task, the ringed arm
should choose the right object or container far more often than the words-only arm.

## Arms (no retraining)

| Arm | Executor | Input |
|---|---|---|
| B | SmolVLA, ankurcw/wmta_B_smolvla_r2, step 10000 (as Study 1) | instruction words only |
| C-Q | SmolVLA, ankurcw/wmta_C_smolvla_r2, step 14000 (as Study 1) | instruction + two rings from Qwen3-VL-2B-Instruct (bf16, greedy) on the first scene frame, drawn as arm C's (arm_c/small_marks.py, PREREG deviation 15) |

Both models run on the cloud model server, as in Study 1.

## Conditions and layouts

30 layouts, 10 per condition, in `layouts/study2.json` (seed 20261208, `scripts/study2_layouts.py`,
config `layouts/study2_config.json`). Objects chosen 8 Dec from one photo of the candidates
(`calib/study2_candidates.jpg`) and cut out of it (`scripts/extract_objects.py`).

| Condition | Target | Others on the table | Container | Words alone can... |
|---|---|---|---|---|
| G1 unseen object | yellow A, pink cylinder, black cap or red block (none in any demo or in Study 1) | one training object | pink tumbler or mug | not name the object |
| G2 lookalikes | one of a pair of identical training objects (blue B, green D or orange cube), named by position: "the left / right ..." (as the scene camera sees it) or "the ... nearest the mug / pink tumbler" | its twin | pink tumbler or mug | not tell the two apart (chance about 50%) |
| G3 unseen container | a training object | none | the yellow bowl, on the pink tumbler's mark (the mug stays on its mark) | not name the container |

Every piece is 200-320 mm from the arm's base (Study 1 deviations 13-14). In G2 the rule picks one
object clearly (at least 50 px apart across the image for left / right, at least 40 mm closer for
"nearest"). In G3 pieces are at least 140 mm from the bowl's mark.

## Procedure

- One session where possible, room as in Study 1 (board on the left, blinds closed, room lights),
  gripper fingers cleaned before the session.
- Layouts run in the file's order, which mixes the three conditions. On each layout both arms run
  back to back, which arm goes first alternating layout by layout (`arm_order`), with the pieces
  re-placed on the ghost between the two trials.
- Runner and limits as Study 1 (`scripts/run_trials.py --study2`): start pose, 120 s, automatic end,
  chunk blending, release at the end.
- If the session must stop, it resumes later with the same setup; trials already scored stand.

## Measures

Scored live with Study 1's rubric (progress 0-4 and what went wrong), then blind re-scored from the
videos as in Study 1 (blind scores are primary).

- **Right choice (RC), the primary measure,** per trial:
  - G1 and G2: the arm went for the asked object: progress 1 or more, or progress 0 with "missed"
    (went near it but not within 3 cm). "Went for the wrong piece" is no; so are froze, timed out or
    other at progress 0 (it chose nothing).
  - G3: the arm carried the piece over the asked container: progress 3 or more. Failing before that
    is no, whatever the reason (grasps of training objects are shared by both arms).
- **Success:** progress 4, as Study 1.
- **Supervisor accuracy:** whether Qwen's rings circled the right object and container, and, as a
  shadow check with no effect on any trial, whether Claude's would have, on the same first frames
  (`scripts/shadow_marks.py`). This separates a supervisor's error from the executor ignoring a
  correct ring.

## Hypotheses

| # | Hypothesis | Supported if | Refuted if | Trials used |
|---|---|---|---|---|
| S1 (primary) | Rings carry choices words cannot | C-Q's RC exceeds B's by at least 25 points, and the exact one-sided McNemar test gives p < 0.05 | C-Q within 10 points of B, or below | all 30 layouts, paired |
| S2 | ...for an unseen object | C-Q's RC exceeds B's by at least 30 points | within 10 points, or below | G1 (10 pairs) |
| S3 | ...for lookalikes | C-Q's RC exceeds B's by at least 30 points | within 10 points, or below | G2 (10 pairs) |
| S4 | ...for an unseen container | C-Q's RC exceeds B's by at least 30 points | within 10 points, or below | G3 (10 pairs) |
| S5 (secondary) | The right choice turns into success | C-Q's success exceeds B's by at least 20 points | within 10 points, or below | all 30 layouts |

A result between the two thresholds is **inconclusive**. S2-S4 are reported with their exact McNemar
p-values, Holm-corrected across the three; with 10 pairs a condition can reach p < 0.05 only with a
lopsided split (5-0, 6-0, 7-1 or better), so S2-S4 are read mainly from the point estimates. As in
Study 1, a difference of 2 or fewer between the discordant counts is called a tie.

## Statistics

RC and success rates with Wilson 95% intervals, per arm and condition. Exact McNemar tests on the
layouts, pairing B and C-Q on the same placement. Supervisor accuracy as counts per condition.

## Re-runs and exclusions

A trial is voided and run again only for a setup or hardware fault unrelated to the arm's decisions:
camera timeout, USB drop, motor overload, a sticky gripper or a piece placed wrongly. At most one
re-run per trial; every void is logged with its reason. Nothing else is excluded.

## Pilot and go / no-go

The 6 pilot layouts (`layouts/pilot.json`, seed 20261209, ids P-11 to P-32, 2 per condition) run
before any scored trial, both arms, as kind `dev`; they count for nothing. The pilot can only:
fix bugs and setup problems, and decide go / no-go:

- **No-go** if C-Q makes the right choice on at most 1 of the 4 G1 and G2 pilot layouts while its
  rings were on the right object (the executor ignores correct rings on new tasks). Study 2 is then
  not run as designed, and the pilot is reported as the finding.
- If Qwen's rings are often on the wrong object in the pilot and Claude's shadow marks are not, a
  third arm C (Claude's rings, step 14000) is added before the scored session, as a deviation.

## Deviations

None yet.
