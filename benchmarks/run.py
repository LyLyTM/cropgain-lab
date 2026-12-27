"""10 exact tables for cropgain-lab. Run: python3 benchmarks/run.py"""
import sys
from fractions import Fraction
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cropgain.core import (  # noqa: E402
    ADJACENT, EXACT, NO_ADJACENT, TOLERANT, adjacent_mass, all_layouts,
    contrast_closed_form, gain, grid_distributions, invalid_adjusted_score,
    mc_hit_set, mean_angular_error, normalize, paired_gain_sign_probs,
    retry_distribution, score, sign,
)


def f(x):
    return f"{float(x):.4f}"


print("== 1. Hit sets by scoring rule / distractor layout / tie rule ==")
for name, layout in (("adjacent {+-1,opp}", ADJACENT),
                     ("no-adjacent {+-2,opp}", NO_ADJACENT),
                     ("adjacent pair only {+-1}", (7, 1)),
                     ("no-adjacent pair {+-2}", (6, 2)),
                     ("one-sided {+1,+2,opp}", (1, 2, 4)),
                     ("far {+-3,opp}", (5, 3, 4))):
    for tie in ("truth", "away", "first", "last"):
        print(f"  {name:28s} tie={tie:6s} hit={sorted(mc_hit_set(layout, tie))}")
print(f"  exact hit={sorted(EXACT)}  tolerant |off|<=1 hit={sorted(TOLERANT)}")

print("\n== 2. Closed-form contrast census (MC-no-adjacent minus exact) ==")
dists = grid_distributions((6, 7, 0, 1, 2), 2)
mc_noadj = mc_hit_set(NO_ADJACENT, "truth")
bad = 0
for crop in dists:
    for base in dists:
        lhs = gain(crop, base, mc_noadj) - gain(crop, base, EXACT)
        if lhs != contrast_closed_form(crop, base):
            bad += 1
print(f"  pairs={len(dists)**2} mismatches={bad} "
      f"(contrast = adjacent-mass(crop) - adjacent-mass(base))")
mc_adj = mc_hit_set(ADJACENT, "truth")
print(f"  MC-adjacent hit set == exact hit set: {mc_adj == EXACT}")

print("\n== 3. Sign flips from scoring rule alone (pair census) ==")
narrow = grid_distributions((7, 0, 1), 3)
for label, hs in (("MC-no-adjacent tie=truth", mc_noadj),
                  ("MC-no-adjacent tie=away", mc_hit_set(NO_ADJACENT, "away")),
                  ("MC one-sided {+1,+2,opp} tie=away", mc_hit_set((1, 2, 4), "away"))):
    flip = zero_cross = total = 0
    for crop in dists:
        for base in dists:
            g_exact, g_mc = gain(crop, base, EXACT), gain(crop, base, hs)
            total += 1
            if sign(g_exact) * sign(g_mc) < 0:
                flip += 1
            elif sign(g_exact) != sign(g_mc):
                zero_cross += 1
    print(f"  {label:28s} strict sign flips {flip}/{total} "
          f"({f(Fraction(flip, total))}), zero-crossings {zero_cross}")

print("\n== 4. Sign flips from baseline alone (initial vs retry vs crop) ==")
flip = zero_cross = total = 0
exact_scores = [score(d, EXACT) for d in narrow]
for s_init, s_retry, s_crop in product(exact_scores, repeat=3):
    g_init = s_crop - s_init
    g_retry = s_crop - s_retry
    total += 1
    if sign(g_init) * sign(g_retry) < 0:
        flip += 1
    elif sign(g_init) != sign(g_retry):
        zero_cross += 1
print(f"  triples={total} strict sign flips {flip} ({f(Fraction(flip, total))}), "
      f"zero-crossings {zero_cross}")

print("\n== 5. Retry as redraw: baseline improvement eats the crop gain ==")
initial = normalize({0: 3, 7: 2, 1: 2, 6: 1, 2: 1, 4: 1})
redraw = normalize({0: 5, 7: 2, 1: 2, 6: 1, 2: 1})
crop = normalize({0: 4, 7: 3, 1: 3, 6: 1, 2: 1})
print(f"  exact scores: initial={f(score(initial, EXACT))} "
      f"redraw={f(score(redraw, EXACT))} crop={f(score(crop, EXACT))}")
for stay in (Fraction(1), Fraction(3, 4), Fraction(1, 2), Fraction(1, 4), Fraction(0)):
    retry = retry_distribution(initial, stay, redraw)
    print(f"  stay={str(stay):4s} retry exact={f(score(retry, EXACT))} "
          f"gain vs initial={f(gain(crop, initial, EXACT))} "
          f"gain vs retry={f(gain(crop, retry, EXACT))} "
          f"gain_MCnoadj vs retry={f(gain(crop, retry, mc_noadj))}")

print("\n== 6. Panel selection on historical outcomes ==")
# Item types: (weight, initial, retry, crop) exact-hit probabilities.
types = [
    (Fraction(1, 2), Fraction(4, 5), Fraction(4, 5), Fraction(4, 5)),  # easy
    (Fraction(1, 4), Fraction(1, 5), Fraction(2, 5), Fraction(4, 5)),  # crop helps
    (Fraction(1, 4), Fraction(4, 5), Fraction(4, 5), Fraction(2, 5)),  # crop hurts
]


def panel_gain(selected):
    num = sum(w * (c - r) for w, i, r, c in selected)
    den = sum(w for w, i, r, c in selected)
    return num / den


print(f"  full panel gain vs retry = {f(panel_gain(types))}")
sel_hist = [(w * (1 - i), i, r, c) for w, i, r, c in types]  # initial wrong
print(f"  panel selected where initial wrong: gain = {f(panel_gain(sel_hist))}")
sel_right = [(w * i, i, r, c) for w, i, r, c in types]
print(f"  panel selected where initial right: gain = {f(panel_gain(sel_right))}")
# Census: all type triples with hit probs in {0,1/5,...,1}, equal weights.
# Integer signs: full ~ sum(c-r); selected-on-initial-wrong ~ sum((5-i)(c-r)).
flip = total = 0
for combo in product(product(range(6), repeat=3), repeat=3):
    full = sum(c - r for i, r, c in combo)
    sel = sum((5 - i) * (c - r) for i, r, c in combo)
    total += 1
    if sign(full) * sign(sel) < 0:
        flip += 1
print(f"  census type-triples={total} selection sign flips {flip} "
      f"({f(Fraction(flip, total))})")

print("\n== 7. Angular error vs exact hit (mass moves to adjacent) ==")
base = normalize({0: 4, 4: 3, 3: 1, 5: 1})
crop2 = normalize({0: 3, 7: 3, 1: 3})
print(f"  base: exact={f(score(base, EXACT))} mean|off|={f(mean_angular_error(base))}")
print(f"  crop: exact={f(score(crop2, EXACT))} mean|off|={f(mean_angular_error(crop2))} "
      f"MC-noadj gain={f(gain(crop2, base, mc_noadj))}")
disagree = total = 0
for crop in dists:
    for b in dists:
        total += 1
        if sign(gain(crop, b, EXACT)) * sign(
                mean_angular_error(b) - mean_angular_error(crop)) < 0:
            disagree += 1
print(f"  census pairs={total} exact-gain vs angular-improvement sign "
      f"disagree {disagree} ({f(Fraction(disagree, total))})")

print("\n== 8. Distractor-layout census (35 layouts, fixed arms) ==")
crop3 = normalize({0: 3, 1: 3, 4: 2})   # errors lean +1
base3 = normalize({0: 4, 7: 3, 4: 1})   # errors lean -1
gains = []
for layout in all_layouts(3):
    gains.append(gain(crop3, base3, mc_hit_set(layout, "truth")))
pos = sum(1 for g in gains if g > 0)
neg = sum(1 for g in gains if g < 0)
print(f"  exact gain={f(gain(crop3, base3, EXACT))} MC gains over 35 layouts: "
      f"min={f(min(gains))} max={f(max(gains))} positive={pos} negative={neg} "
      f"zero={35 - pos - neg}")
hit_sizes = {}
for layout in all_layouts(3):
    hs = mc_hit_set(layout, "truth")
    hit_sizes[hs] = hit_sizes.get(hs, 0) + 1
print(f"  distinct hit sets over 35 layouts: {len(hit_sizes)}; "
      + ", ".join(f"{sorted(hs)}x{c}" for hs, c in
                  sorted(hit_sizes.items(), key=lambda kv: -kv[1])))

print("\n== 9. Parser invalidity: counted wrong vs excluded ==")
crop4 = normalize({0: 11, 7: 4, 1: 4, 4: 1})     # exact 11/20
base4 = normalize({0: 1, 7: 1, 1: 1, 4: 1})      # exact 1/4... adjusted below
base4 = normalize({0: 10, 7: 5, 1: 5})            # exact 1/2
for q_crop in (Fraction(0), Fraction(1, 10), Fraction(1, 5), Fraction(3, 10)):
    for mode in ("wrong", "excluded"):
        g = (invalid_adjusted_score(crop4, EXACT, q_crop, mode)
             - invalid_adjusted_score(base4, EXACT, Fraction(1, 20), mode))
        print(f"  crop invalid={str(q_crop):5s} mode={mode:9s} gain={f(g)}")

print("\n== 10. Finite panel: exact sign-error probability of paired gain ==")
for n in (50, 208, 567, 996):
    neg, zero, pos = paired_gain_sign_probs(Fraction(3, 50), Fraction(1, 25), n)
    print(f"  n={n:5d} true mean gain=+0.0200  P(measured<0)={f(neg)} "
          f"P(=0)={f(zero)} P(>0)={f(pos)}")
for n in (208, 996):
    neg, zero, pos = paired_gain_sign_probs(Fraction(1, 25), Fraction(3, 100), n)
    print(f"  n={n:5d} true mean gain=+0.0100  P(measured<0)={f(neg)} "
          f"P(=0)={f(zero)} P(>0)={f(pos)}")
