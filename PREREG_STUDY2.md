# Preregistration, Study 2: Can the supervisor's rings do what words cannot?

Frozen: 8 Dec 2026, at the commit that adds this line, after the pilot (below) and before any scored
Study 2 trial. Later changes are listed under Deviations.

## Question

Study 1 used objects and instructions the policies were trained on, where words alone often work
(B 15/30, C 19/30, C-Q 16/30, live scores). Study 2 asks the cases where words cannot carry the
choice: an object never seen in training, and two identical objects told apart only by position. If
a vision-language supervisor's rings carry the choice, the ringed arm should go for the right object
far more often than the words-only arm.

## Arms (no retraining)

| Arm | Executor | Input |
|---|---|---|
| B | SmolVLA, ankurcw/wmta_B_smolvla_r2, step 10000 (as Study 1) | instruction words only |
| C-Q | SmolVLA, ankurcw/wmta_C_smolvla_r2, step 14000 (as Study 1) | instruction + two rings from Qwen3-VL-2B-Instruct (bf16, greedy) on the first scene frame, drawn as arm C's (arm_c/small_marks.py, PREREG deviation 15) |

Both models run on the cloud model server, as in Study 1.

## Conditions and layouts

30 layouts, 15 per condition, in `layouts/study2.json` (seed 20261208, `scripts/study2_layouts.py`,
config `layouts/study2_config.json`). New objects chosen 8 Dec from one photo of the candidates
(`calib/study2_candidates.jpg`) and cut out of it (`scripts/extract_objects.py`).

| Condition | Target | Others on the table | Container | Words alone | Chance of the right first choice |
|---|---|---|---|---|---|
| G1 unseen object | yellow A, pink cylinder, black cap or red block (none in any demo or in Study 1), 3-4 layouts each | two different training objects (orange cube, blue B, green D) | pink tumbler or mug, each object to both | cannot name the object | about 1 in 3 |
| G2 lookalikes | one of a pair of identical training objects (blue B, green D or orange cube, 5 layouts each), named by position: "the left / right ..." (as the scene camera sees it) or "the ... nearest the mug / pink tumbler" | its twin | pink tumbler or mug | cannot tell the two apart | about 1 in 2 |

Every piece is 200-320 mm from the arm's base (Study 1 deviations 13-14). In G2 the rule picks one
object clearly: at least 50 px apart across the image for left / right, at least 40 mm closer for
"nearest".

## Procedure

- One session where possible, room as in Study 1 (board on the left, blinds closed, room lights),
  gripper fingers cleaned before the session.
- Layouts run in the file's order, which mixes the two conditions. On each layout both arms run
  back to back, which arm goes first alternating layout by layout (`arm_order`), with the pieces
  re-placed on the ghost between the two trials.
- Runner and limits as Study 1 (`scripts/run_trials.py --study2`): start pose, 120 s, automatic end,
  chunk blending, release at the end.
- If the session must stop, it resumes later with the same setup; trials already scored stand.

## Measures

- **Right choice (RC), the primary measure:** the object the gripper went for FIRST was the asked
  one. Scored per trial with three answers: the asked one / another object / none (never went for
  any object; counts as not right). Whatever happened after the first approach does not change it.
- **Success:** progress 4, as in Study 1 (progress 0-4 and what went wrong are scored as in Study 1).
- **Supervisor accuracy:** whether Qwen's rings circled the right object and container, and, as a
  shadow check with no effect on any trial, whether Claude's would have, on the same first frames
  (`scripts/shadow_marks.py`).

Scored live in the runner (the first-choice question comes before progress), then blind re-scored
from the videos as in Study 1, with the same three questions; the blind scores are primary.

## Hypotheses

| # | Hypothesis | Supported if | Refuted if | Trials used |
|---|---|---|---|---|
| S1 (primary) | Rings carry choices words cannot | C-Q's RC exceeds B's by at least 25 points, and the exact one-sided McNemar test gives p < 0.05 | C-Q within 10 points of B, or below | all 30 layouts, paired |
| S2 | ...for an unseen object | C-Q's RC exceeds B's by at least 30 points | within 10 points, or below | G1 (15 pairs) |
| S3 | ...for lookalikes | C-Q's RC exceeds B's by at least 30 points | within 10 points, or below | G2 (15 pairs) |
| S4 (secondary) | The right choice turns into success | C-Q's success exceeds B's by at least 20 points | within 10 points, or below | all 30 layouts |

A result between the two thresholds is **inconclusive**. S2 and S3 are reported with their exact
McNemar p-values, Holm-corrected across the two. As in Study 1, a difference of 2 or fewer between
the discordant counts is called a tie.

## Statistics

RC and success rates with Wilson 95% intervals, per arm and condition. Exact McNemar tests on the
layouts, pairing B and C-Q on the same placement. Supervisor accuracy as counts per condition.

## Re-runs and exclusions

A trial is voided and run again only for a setup or hardware fault unrelated to the arm's decisions:
camera timeout, USB drop, motor overload, a sticky gripper or a piece placed wrongly. At most one
re-run per trial; every void is logged with its reason. Nothing else is excluded.

## Pilot (8 Dec 2026) and the changes it led to

6 layouts (`layouts/pilot.json`, seed 20261209, P-11 to P-32, 2 each of G1, G2 and a third
condition, G3: an unseen container, the yellow bowl on the pink tumbler's mark), both arms, kind
`dev`; they count for nothing.

- Supervisors: Qwen's and Claude's rings were on the right object and the right container in all 6
  (1-8 px from the layout positions), left / right and "nearest" included. No arm C is added.
- Go / no-go (written before the pilot): no-go if C-Q made the right choice on at most 1 of the 4
  G1 and G2 layouts with correct rings. It made it on 4 of 4: go.
- Changes before this freeze:
  1. **Right choice = the first object approached.** The pilot's draft rule (progress 1 or more)
     counted a late correction: on P-21, B first took the wrong B over the container, and only later
     reached the right one.
  2. **G3 dropped.** With the bowl in place of the tumbler both arms failed before the container
     choice could matter (3 of 4 trials never got past progress 0 with training objects), so G3
     cannot measure the choice it was built for. It is reported as a pilot finding: replacing one
     container breaks the executor.
  3. **15 layouts each for G1 and G2** (was 10 each of G1-G3), keeping 30 pairs.
  4. **G1 with two training distractors** (was one), lowering words-only chance from 1 in 2 to 1 in 3.
- Also seen: on P-12 C-Q grasped the pink cylinder (gripper reading 13.3, as for a held piece) and then
  returned to its start pose holding it until the time ran out. Watched for, not acted on.

## Deviations

None yet.
