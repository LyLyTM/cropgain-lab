import sys
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cropgain.core import (  # noqa: E402
    ADJACENT, EXACT, NO_ADJACENT, TOLERANT, all_layouts,
    contrast_closed_form, gain, grid_distributions,
    invalid_adjusted_score, mc_hit_set, mc_pick, mean_angular_error,
    normalize, paired_gain_sign_probs, retry_distribution, score,
)


class TestHitSets(unittest.TestCase):
    def test_mc_adjacent_equals_exact_all_ties(self):
        for tie in ("truth", "away", "first", "last"):
            self.assertEqual(mc_hit_set(ADJACENT, tie), EXACT)

    def test_mc_no_adjacent_tie_decides_everything(self):
        self.assertEqual(mc_hit_set(NO_ADJACENT, "truth"), TOLERANT)
        self.assertEqual(mc_hit_set(NO_ADJACENT, "away"), EXACT)
        self.assertEqual(mc_hit_set(NO_ADJACENT, "first"), TOLERANT)
        self.assertEqual(mc_hit_set(NO_ADJACENT, "last"), EXACT)

    def test_far_distractors_tolerant_any_tie(self):
        for tie in ("truth", "away", "first", "last"):
            self.assertEqual(mc_hit_set((5, 3, 4), tie), TOLERANT)

    def test_one_sided_layout_asymmetric(self):
        self.assertEqual(mc_hit_set((1, 2, 4), "truth"), frozenset({0, 6, 7}))
        self.assertEqual(mc_hit_set((1, 2, 4), "away"), frozenset({0, 7}))

    def test_layout_census_eight_hit_sets(self):
        seen = {}
        for layout in all_layouts(3):
            hs = mc_hit_set(layout, "truth")
            seen[hs] = seen.get(hs, 0) + 1
        self.assertEqual(len(seen), 8)
        self.assertEqual(seen[EXACT], 5)
        self.assertEqual(seen[TOLERANT], 8)
        self.assertEqual(sum(seen.values()), 35)

    def test_pick_nearest(self):
        self.assertEqual(mc_pick(2, (0, 7, 1, 4)), 1)
        self.assertEqual(mc_pick(1, (0, 6, 2, 4), "truth"), 0)
        self.assertEqual(mc_pick(1, (0, 6, 2, 4), "away"), 2)


class TestContrast(unittest.TestCase):
    def test_closed_form_census(self):
        dists = grid_distributions((6, 7, 0, 1, 2), 1)
        mc = mc_hit_set(NO_ADJACENT, "truth")
        for crop in dists:
            for base in dists:
                self.assertEqual(
                    gain(crop, base, mc) - gain(crop, base, EXACT),
                    contrast_closed_form(crop, base))

    def test_contrast_can_flip_sign(self):
        crop = normalize({0: 3, 7: 3, 1: 3})
        base = normalize({0: 4, 4: 3, 3: 1, 5: 1})
        self.assertLess(gain(crop, base, EXACT), 0)
        self.assertGreater(gain(crop, base, TOLERANT), 0)
        self.assertLess(mean_angular_error(crop), mean_angular_error(base))


class TestBaselines(unittest.TestCase):
    def test_retry_redraw_eats_gain(self):
        initial = normalize({0: 3, 7: 2, 1: 2, 6: 1, 2: 1, 4: 1})
        redraw = normalize({0: 5, 7: 2, 1: 2, 6: 1, 2: 1})
        crop = normalize({0: 4, 7: 3, 1: 3, 6: 1, 2: 1})
        self.assertGreater(gain(crop, initial, EXACT), 0)
        retry = retry_distribution(initial, Fraction(1, 2), redraw)
        self.assertLess(gain(crop, retry, EXACT), 0)
        self.assertGreater(gain(crop, retry, TOLERANT), 0)

    def test_retry_stay_one_is_initial(self):
        initial = normalize({0: 1, 1: 1})
        redraw = normalize({0: 1})
        self.assertEqual(
            retry_distribution(initial, Fraction(1), redraw), initial)

    def test_panel_selection_flips(self):
        # (weight, initial, retry, crop) exact-hit probabilities
        types = [
            (Fraction(1, 2), Fraction(4, 5), Fraction(4, 5), Fraction(4, 5)),
            (Fraction(1, 4), Fraction(1, 5), Fraction(2, 5), Fraction(4, 5)),
            (Fraction(1, 4), Fraction(4, 5), Fraction(4, 5), Fraction(2, 5)),
        ]

        def panel(sel):
            return (sum(w * (c - r) for w, i, r, c in sel)
                    / sum(w for w, i, r, c in sel))

        self.assertEqual(panel(types), 0)
        wrong = [(w * (1 - i), i, r, c) for w, i, r, c in types]
        right = [(w * i, i, r, c) for w, i, r, c in types]
        self.assertEqual(panel(wrong), Fraction(6, 35))
        self.assertEqual(panel(right), Fraction(-6, 65))


class TestInvalidAndFinitePanel(unittest.TestCase):
    def test_invalid_mode_flips_gain(self):
        crop = normalize({0: 11, 7: 4, 1: 4, 4: 1})
        base = normalize({0: 10, 7: 5, 1: 5})
        g_wrong = (invalid_adjusted_score(crop, EXACT, Fraction(1, 5), "wrong")
                   - invalid_adjusted_score(base, EXACT, Fraction(1, 20), "wrong"))
        g_excl = (invalid_adjusted_score(crop, EXACT, Fraction(1, 5), "excluded")
                  - invalid_adjusted_score(base, EXACT, Fraction(1, 20), "excluded"))
        self.assertLess(g_wrong, 0)
        self.assertEqual(g_excl, Fraction(1, 20))

    def test_sign_probs_sum_to_one(self):
        neg, zero, pos = paired_gain_sign_probs(
            Fraction(3, 50), Fraction(1, 25), 208)
        self.assertEqual(neg + zero + pos, 1)
        self.assertGreater(neg, Fraction(1, 10))   # ~0.1517 despite +0.02 mean
        self.assertLess(neg, Fraction(1, 5))

    def test_sign_error_shrinks_with_n(self):
        small = paired_gain_sign_probs(Fraction(3, 50), Fraction(1, 25), 50)[0]
        big = paired_gain_sign_probs(Fraction(3, 50), Fraction(1, 25), 996)[0]
        self.assertGreater(small, big)

    def test_symmetric_gain(self):
        neg, zero, pos = paired_gain_sign_probs(
            Fraction(1, 10), Fraction(1, 10), 10)
        self.assertEqual(neg, pos)


class TestBasics(unittest.TestCase):
    def test_normalize_and_score(self):
        d = normalize({0: 1, 1: 3})
        self.assertEqual(score(d, EXACT), Fraction(1, 4))
        self.assertEqual(sum(d), 1)

    def test_grid_size(self):
        self.assertEqual(len(grid_distributions((7, 0, 1), 3)), 63)
        self.assertEqual(len(grid_distributions((6, 7, 0, 1, 2), 2)), 242)

    def test_layout_gain_range(self):
        crop = normalize({0: 3, 1: 3, 4: 2})
        base = normalize({0: 4, 7: 3, 4: 1})
        gains = [gain(crop, base, mc_hit_set(l, "truth"))
                 for l in all_layouts(3)]
        self.assertEqual(min(gains), Fraction(-1, 2))
        self.assertEqual(max(gains), Fraction(1, 4))
        self.assertEqual(sum(1 for g in gains if g > 0), 10)


if __name__ == "__main__":
    unittest.main()
