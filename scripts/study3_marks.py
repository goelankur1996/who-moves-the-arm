"""Study 3: freeze the rings. For each Study 2 layout, take the two points that Qwen3-VL-2B gave
arm C-Q in its scored (non-void) Study 2 trial and write them to layouts/study3_marks.json.
Arm B-R draws exactly these rings in Study 3, so B-R and C-Q see the same rings on each layout
(PREREG_STUDY3.md). Run once, before the freeze; the output is committed and never regenerated.

    python scripts/study3_marks.py
"""
import csv
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
C_REPO = "ankurcw/wmta_C_smolvla_r2"

rows = [r for r in csv.DictReader(open(REPO / "results" / "trials.csv"))
        if r["kind"] == "study2" and r["arm"] == "C-Q" and r["void"] != "True" and r["model_repo"] == C_REPO]
marks = {}
for r in rows:
    assert r["layout_id"] not in marks, f"two scored C-Q trials on {r['layout_id']}"
    marks[r["layout_id"]] = {"grasp": json.loads(r["marks_grasp"]), "release": json.loads(r["marks_release"]),
                             "model": r["marks_model"], "from_trial": r["trial_id"]}
layouts = [L["layout_id"] for L in json.load(open(REPO / "layouts" / "study2.json"))["layouts"] if L["set"] == "study2"]
missing = [x for x in layouts if x not in marks]
assert not missing, f"no scored C-Q trial for {missing}"
out = REPO / "layouts" / "study3_marks.json"
json.dump({"meta": {"source": "results/trials.csv, kind study2, arm C-Q, scored trials",
                    "note": "frozen for Study 3; G1-10 keeps Qwen's wrong grasp point, as C-Q saw it"},
           "marks": {x: marks[x] for x in layouts}}, open(out, "w"), indent=1)
print(f"{len(layouts)} layouts -> {out.relative_to(REPO)}")
