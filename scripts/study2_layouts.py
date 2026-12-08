"""Study 2 layouts: tasks that words alone cannot specify (PREREG_STUDY2.md, to be written before any scored trial).

    python scripts/study2_layouts.py        # reads layouts/study2_config.json
                                            # writes layouts/study2.json and layouts/img/G*.jpg
    python scripts/study2_layouts.py --pilot   # also the pilot (drawn once on 8 Dec; do not redraw)

After the pilot (8 Dec): conditions G1 and G2 only, 15 layouts each, G1 with two training
distractors (PREREG_STUDY2, "Changes after the pilot"). G3 stays in the code for the record.

Conditions (n layouts each, from the config; the pilot had all three):
  G1 unseen object      the target is an object never in the demos (cut from a photo,
                        scripts/extract_objects.py); n_distractors training objects as distractors.
  G2 lookalikes         `copies` identical training objects (a pair: two blue Bs, two green Ds or two
                        orange cubes, in turn); the target is singled out by position, "the left /
                        right <object>" (as the scene camera sees it; "leftmost" with three) or
                        "the <object> nearest the mug / pink tumbler" (then put in the other container).
                        Each layout is redrawn until the rule picks one object clearly: by at least
                        SEP_PX across the image for left/right, SEP_MM closer for "nearest".
  G3 unseen container   a training object alone; the new container sits on one container mark,
                        the usual other container stays on its own mark.
Same table geometry and clearances as scripts/layouts.py (G3: BOWL_CLEAR_MM from the bowl's mark), every piece 200-320 mm from the arm's base
(deviations 13-14). Arms B and C-Q take turns on each layout, which arm goes first alternating, and
the conditions are mixed through the session. The pilot (P-01...) is drawn the same way with its own
seed, 2 layouts per condition, kind 'dev'.
"""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import layouts as LY  # noqa: E402
from ghost import RIMS  # noqa: E402

CONFIG = "layouts/study2_config.json"
SEP_PX, SEP_MM = 50, 40
BOWL_CLEAR_MM = 140  # G3: piece centre to the new container's mark (its rim reaches 60-80 mm out in the table plane; usual 80)


def noun(obj):
    return LY.phrase(obj)[len("the "):]


def place(geo, rng, objs, band, check=None, tries=2000):
    """Positions for objs (list of (id, role, instance)) inside the band; check(pieces) must hold."""
    for _ in range(tries):
        taken, pieces = [], []
        for obj, role, inst in objs:
            for _ in range(1000):
                q = geo.sample(rng, taken)
                if band[0] <= np.hypot(*q) <= band[1]:
                    break
            else:
                raise RuntimeError("no spot in the distance band")
            taken.append(q)
            u, v = geo.to_px(q)
            p = {"id": obj, "role": role, "table_mm": [round(float(q[0]), 1), round(float(q[1]), 1)],
                 "pixel": [round(float(u), 1), round(float(v), 1)], "yaw_deg": round(float(rng.uniform(0, 360)), 1)}
            if inst is not None:
                p["instance"] = inst
            pieces.append(p)
        if check is None or check(pieces):
            return pieces
    raise RuntimeError("could not satisfy the layout rule; loosen SEP_PX / SEP_MM")


def rule_check(rule, geo):
    def target(ps):
        return [p for p in ps if p["role"] == "target"][0], [p for p in ps if p["role"] != "target"]
    if rule in ("leftmost", "rightmost"):
        s = 1 if rule == "leftmost" else -1
        return lambda ps: all(s * (o["pixel"][0] - target(ps)[0]["pixel"][0]) >= SEP_PX for o in target(ps)[1])
    c = rule[len("nearest_"):]
    cq = geo.cont_mm[c]
    d = lambda p: np.linalg.norm(np.array(p["table_mm"]) - cq)  # noqa: E731
    return lambda ps: all(d(o) - d(target(ps)[0]) >= SEP_MM for o in target(ps)[1])


def instruction_g2(rule, obj, container, copies):
    if rule in ("leftmost", "rightmost"):
        side = rule if copies > 2 else rule[:-len("most")]
        return f"put the {side} {noun(obj)} in {LY.phrase(container)}"
    return f"put the {noun(obj)} nearest {LY.phrase(rule[len('nearest_'):])} in {LY.phrase(container)}"


def make(geo, rng, cfg, cond, i, lid, set_name, band):
    L = {"layout_id": lid, "set": set_name, "condition": cond, "image": f"layouts/img/{lid}.jpg"}
    if cond == "G1":
        n_t = len(cfg["G1"]["targets"])
        t = cfg["G1"]["targets"][i % n_t]
        c = LY.CONTAINERS[(i + i // n_t) % 2]  # each object goes to both containers over the set
        k = cfg["G1"].get("n_distractors", 1)
        ds = [cfg["G1"]["distractors"][j] for j in rng.permutation(len(cfg["G1"]["distractors"]))[:k]]
        pieces = place(geo, rng, [(t, "target", None)] + [(d, "distractor", None) for d in ds], band)
        L.update(instruction=f"put {LY.phrase(t)} in {LY.phrase(c)}", target=t, container=c)
    elif cond == "G2":
        g = cfg["G2"]
        rule = g["rules"][i % len(g["rules"])]
        obj = g["objects"][i % len(g["objects"])]
        c = LY.CONTAINERS[i % 2]
        if rule.startswith("nearest_") and rule[len("nearest_"):] == c:
            c = [x for x in LY.CONTAINERS if x != c][0]
        objs = [(obj, "target", 1)] + [(obj, "distractor", k) for k in range(2, g["copies"] + 1)]
        pieces = place(geo, rng, objs, band, rule_check(rule, geo))
        L.update(instruction=instruction_g2(rule, obj, c, g["copies"]), target=obj, container=c, rule=rule)
    else:
        g = cfg["G3"]
        nc = g["container"]
        t = g["targets"][i % len(g["targets"])]
        mark = LY.catalog()[nc]["mark"]
        far = lambda ps: all(np.linalg.norm(np.array(p["table_mm"]) - geo.cont_mm[mark]) >= BOWL_CLEAR_MM for p in ps)  # noqa: E731
        pieces = place(geo, rng, [(t, "target", None)], band, far)
        other = [x for x in LY.CONTAINERS if x != mark][0]
        L.update(instruction=f"put {LY.phrase(t)} in {LY.phrase(nc)}", target=t, container=nc,
                 new_container=nc, replaces=mark,
                 rims={other: list(RIMS[other]), nc: LY.catalog()[nc]["rim"]})
    L["pieces"] = pieces
    return L


def build(geo, cfg, seed, set_name, prefix, per_cond, band):
    rng = np.random.default_rng(seed)
    out = []
    for cond in cfg.get("conditions", ["G1", "G2", "G3"]):
        for i in range(per_cond):
            lid = f"{cond}-{i + 1:02d}" if prefix == "G" else f"P-{cond[1]}{i + 1}"
            out.append(make(geo, rng, cfg, cond, i, lid, set_name, band))
    order = rng.permutation(len(out))  # mix the conditions through the session
    out = [out[k] for k in order]
    for k, L in enumerate(out):
        L["arm_order"] = ["B", "C-Q"] if k % 2 == 0 else ["C-Q", "B"]
    return out


def main():
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    cfg = json.load(open(CONFIG))
    cat = LY.catalog()
    conds = cfg.get("conditions", ["G1", "G2", "G3"])
    need = set(cfg["G1"]["targets"]) | set(cfg["G2"]["objects"]) | ({cfg["G3"]["container"]} if "G3" in conds else set())
    missing = [o for o in need if o not in cat and o not in LY.SHAPES]
    assert not missing, f"not photographed yet: {missing} (scripts/capture_object.py)"
    geo = LY.Geometry(LY.CALIB, LY.BASE)
    band = cfg.get("band_mm", [200, 320])
    meta = {**json.load(open(f"{LY.OUT}/layouts.json"))["meta"], "config": cfg, "band_mm": band,
            "sep_px": SEP_PX, "sep_mm": SEP_MM}
    jobs = [("study2", cfg["seed"], "study2", "G", cfg["n"])]
    if "--pilot" in sys.argv:  # the pilot's layouts were drawn once (8 Dec, G1-G3) and are kept as run
        jobs.append(("pilot", cfg["pilot_seed"], "pilot", "P", cfg["pilot_per_condition"]))
    for name, seed, set_name, prefix, n in jobs:
        ls = build(geo, cfg, seed, set_name, prefix, n, band)
        for L in ls:
            cv2.imwrite(L["image"], LY.render(geo, L), [cv2.IMWRITE_JPEG_QUALITY, 90])
        json.dump({"meta": meta, "layouts": ls}, open(f"layouts/{name}.json", "w"), indent=1)
        print(f"{len(ls)} {name} layouts -> layouts/{name}.json")
        for L in ls:
            print(f"  {L['layout_id']}  {' / '.join(L['arm_order'])}  {L['instruction']}")


if __name__ == "__main__":
    main()
