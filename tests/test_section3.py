"""Reproduce the verification results in Section 3."""
from pathlib import Path
import sys
import unittest

PROJECT_DIR = Path(__file__).resolve().parents[1]

for folder in (PROJECT_DIR / "src", PROJECT_DIR):
    if (folder / "renderreal_eval.py").is_file() and (folder / "leak_sim.py").is_file():
        sys.path.insert(0, str(folder))
        break
else:
    raise FileNotFoundError("Expected renderreal_eval.py and leak_sim.py in src/ or the project root.")


class TestSection3(unittest.TestCase):
    def test_reference_values(self):
        from statistics import NormalDist
        import numpy as np

        from leak_sim import cluster_ci, shortcut
        from renderreal_eval import auroc, claim_sensitivity, far_at_fpr

        # Gaussian reference check
        rng = np.random.default_rng(12345)
        real_scores = rng.normal(0, 1, 200_000)
        render_scores = rng.normal(1, 1, 200_000)

        normal = NormalDist()
        expected_far = normal.cdf(normal.inv_cdf(0.99) - 1)
        expected_auc = normal.cdf(1 / np.sqrt(2))

        far = far_at_fpr(real_scores, render_scores, fpr=0.01)
        auc = auroc(real_scores, render_scores)

        assert abs(far - expected_far) < 0.005
        assert abs(auc - expected_auc) < 0.005
        print(f"Gaussian FAR:   {far:.3f} (theory {expected_far:.3f})")
        print(f"Gaussian AUROC: {auc:.3f} (theory {expected_auc:.3f})")

        # Paired caption effect with a known log-odds shift of 1
        rng = np.random.default_rng(314)
        sessions = np.repeat(np.arange(600), 20)
        neutral_logit = -1.3 + 0.8 * rng.normal(size=sessions.size)
        neutral = rng.binomial(1, 1 / (1 + np.exp(-neutral_logit)))
        claim = rng.binomial(1, 1 / (1 + np.exp(-(neutral_logit + 1))))

        paired = claim_sensitivity(neutral, claim, sessions=sessions, B=2000, seed=21)
        low, high = paired["ci95"]
        assert low < 1 < high
        print(f"Paired log OR:  {paired['log_or']:.2f} (95% CI {low:.2f}–{high:.2f})")

        # Check the raw-trained detector row in the shortcut table
        raw = shortcut()["trained on raw"]
        raw_auroc = tuple(round(value, 2) for value in raw.values())
        assert raw_auroc == (0.95, 0.66, 0.58, 0.55)
        print(f"Raw-trained detector AUROC: {raw_auroc}")

        # Reproduce the 60-session row and check what the reference rate measures
        cluster = cluster_ci(60, 20, 0.3)
        detected_rate = cluster["true"]
        cluster_far = 1 - detected_rate

        assert abs(cluster_far - expected_far) < 1e-12
        assert round(100 * cluster["cover_naive"]) == 73
        assert round(100 * cluster["cover_boot"]) == 93

        print(f"Cluster detection rate: {detected_rate:.1%}")
        print(f"Cluster false-authentic rate: {cluster_far:.1%}")
        print(f"Interval coverage: {cluster['cover_naive']:.0%} naive, "
              f"{cluster['cover_boot']:.0%} session bootstrap")
        print("\nPASS: Cell 36 verification checks.")

    def test_tables_and_edge_cases(self):
        # Cell 37: Verify the remaining Section 3 results and metric edge cases

        import math

        import numpy as np

        from leak_sim import cluster_ci, moderator, shortcut
        from renderreal_eval import (
            auroc,
            claim_sensitivity,
            clips_needed,
            far_at_fpr,
            precision_at_base_rate,
            session_bootstrap,
            threshold_at_fpr,
        )

        # Table: shortcut leakage across all detector and capture tiers
        expected_shortcut = {
            "trained on raw": (0.95, 0.66, 0.58, 0.55),
            "trained on harmonized": (0.71, 0.71, 0.71, 0.63),
            "content only (oracle weights)": (0.71, 0.71, 0.71, 0.63),
        }

        shortcut_results = shortcut()
        assert shortcut_results.keys() == expected_shortcut.keys()
        for name, tier_results in shortcut_results.items():
            observed = tuple(round(float(value), 2) for value in tier_results.values())
            assert observed == expected_shortcut[name], (name, observed)
        print("PASS: All 12 shortcut AUROC entries.")

        # Table: interval coverage and mean width, in percent
        cluster_cases = [
            (20, 5, 0.3, (89, 89, 11.3, 12.6)),
            (60, 5, 0.3, (89, 92, 6.5, 7.6)),
            (60, 20, 0.3, (73, 93, 3.3, 5.7)),
            (200, 5, 0.3, (89, 94, 3.6, 4.3)),
            (60, 5, 0.0, (95, 94, 6.6, 6.3)),
        ]

        for session_count, clips_per_session, icc, expected in cluster_cases:
            result = cluster_ci(session_count, clips_per_session, icc)
            observed = (
                round(100 * float(result["cover_naive"])),
                round(100 * float(result["cover_boot"])),
                round(100 * float(result["width_naive"]), 1),
                round(100 * float(result["width_boot"]), 1),
            )
            assert observed == expected, (session_count, clips_per_session, icc, observed)
            print(f"PASS: Cluster {session_count} × {clips_per_session}, ICC={icc}: {observed}")

        # Base-rate precision table and sample-size example
        for base_rate, expected in [
            (0.001, (4.8, 33, 83)),
            (0.0001, (0.5, 4.8, 33)),
        ]:
            precision = [
                100 * precision_at_base_rate(0.5, fpr, base_rate)
                for fpr in (0.01, 0.001, 0.0001)
            ]
            decimals = (1, 0, 0) if base_rate == 0.001 else (1, 1, 0)
            observed = tuple(round(value, digits) for value, digits in zip(precision, decimals))
            assert observed == expected, (base_rate, observed)

        sizes = tuple(round(clips_needed(0.092, 0.02, 0.3, m)) for m in (1, 5, 10, 20))
        assert sizes == (802, 1765, 2968, 5375)
        print("PASS: Base-rate precision and sample-size planning.")

        # Claim sensitivity examples reported in Section 3
        moderator_results = moderator()
        for key, expected in [
            ("A (low base rate)|1.0", (12, 14, 0.91)),
            ("B (high base rate)|1.0", (41, 22, 0.88)),
        ]:
            result = moderator_results[key]
            observed = (
                round(100 * float(result["far_neutral"])),
                round(100 * float(result["cs_prob"])),
                round(float(result["cs_logodds"]), 2),
            )
            assert observed == expected, (key, observed)
        print("PASS: Both moderator examples.")

        # Toolkit edge cases: tied scores, whole-session resampling, sparse verdicts
        assert auroc([0.5, 0.5], [0.5, 0.5]) == 0.5
        real_scores = np.array([0.2, 0.4, 0.4, 0.5])
        threshold = threshold_at_fpr(real_scores, 0.5)
        assert threshold == 0.5
        assert np.mean(real_scores >= threshold) == 0.25
        assert math.isclose(far_at_fpr(real_scores, [0.49, 0.50, 0.51], 0.5), 1 / 3)

        interval = session_bootstrap([0, 0, 1, 1], [0, 0, 1, 1], B=2000, seed=0)
        assert interval == (0.5, 0.0, 1.0)

        no_change = claim_sensitivity([0, 1], [0, 1])
        one_change = claim_sensitivity([0, 0], [0, 1])
        assert no_change["log_or"] == 0.0
        assert math.isclose(one_change["log_or"], math.log(3))
        assert one_change["rate_diff_points"] == 50.0
        print("PASS: Metric edge cases with the current continuity correction.")

        print("\nPASS: Cell 37 verification checks.")

    def test_conditional_caption_effect(self):
        import math

        import numpy as np
        from renderreal_eval import claim_sensitivity

        # Reproduce the seeded example reported in the paper.
        rng = np.random.default_rng(314)
        sessions = np.repeat(np.arange(600), 20)
        logits = -1.3 + 0.8 * rng.normal(size=sessions.size)
        neutral = rng.binomial(1, 1 / (1 + np.exp(-logits)))
        claim = rng.binomial(1, 1 / (1 + np.exp(-(logits + 1))))

        result = claim_sensitivity(
            neutral, claim, sessions=sessions, method="conditional", B=2000, seed=21
        )
        self.assertEqual(result["status"], "finite")
        self.assertEqual(result["bootstrap_defined"], 2000)
        self.assertAlmostEqual(result["log_or"], 0.9951, places=4)
        np.testing.assert_allclose(
            result["ci95"], (0.9324, 1.0589), atol=0.0001, rtol=0
        )
        print(
            f"Conditional paired log OR: {result['log_or']:.4f}; "
            f"95% session interval: {result['ci95'][0]:.4f} to {result['ci95'][1]:.4f}"
        )

        gain_only = claim_sensitivity([0, 0], [0, 1], method="conditional")
        self.assertEqual(gain_only["status"], "separated")
        self.assertEqual(gain_only["log_or"], math.inf)

        unchanged = claim_sensitivity([0, 1], [0, 1], method="conditional")
        self.assertEqual(unchanged["status"], "no_discordant_pairs")
        self.assertIsNone(unchanged["log_or"])

        sparse = claim_sensitivity(
            [0, 1], [1, 0], sessions=["A", "B"], method="conditional"
        )
        self.assertEqual(sparse["ci95"], (-math.inf, math.inf))

        undefined = claim_sensitivity(
            [0, 0], [1, 0], sessions=["A", "B"], method="conditional"
        )
        self.assertIsNone(undefined["ci95"])
        self.assertGreater(undefined["bootstrap_undefined"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
