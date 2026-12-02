import sys
import unittest
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import analysis as a
from outcome import analyse_circadian_component, attach_posterior, fit_outcome
from schedules import average_no_detection, probabilities_for_patient
from validation import make_masked_panel


class MethodsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = pd.read_csv(ROOT / "data/synthetic_screenings.csv")
        patients = pd.read_csv(ROOT / "data/synthetic_patients.csv")
        all_events, events, audit, eligible = a.prepare_events(raw, patients)
        cls.selected, _, _, cls.audit = a.select_cohort(all_events, events, eligible, audit)
        cls.panel = a.build_panel(cls.selected, 2)

    def test_counts(self):
        self.assertEqual(len(self.selected), self.panel.n_events.sum())
        self.assertEqual(self.audit["duplicate_event_rows_removed"], 0)
        self.assertEqual(self.audit["analytic_cohort"], self.panel.patient_id.nunique())
        self.assertFalse(self.panel.duplicated(["patient_id", "bin_index"]).any())
        self.assertTrue(self.panel.loc[self.panel.O_bin.eq(0), "Y_obs"].isna().all())
        self.assertEqual(a.build_panel(self.selected, 1).n_events.sum(), len(self.selected))

    def test_history_and_mask(self):
        p = self.panel
        first = p.groupby("patient_id").head(1)
        self.assertTrue(first.last_Y_missing.eq(1).all())

        masked, held = make_masked_panel(p)
        matched = masked.merge(held, on=["patient_id", "bin_index"], validate="one_to_one")

        self.assertEqual(len(matched), len(held))
        self.assertTrue(matched.Y_obs.isna().all())
        self.assertTrue(matched.O_bin.eq(0).all())
        self.assertEqual(len(held), held.patient_id.nunique())

        for _, g in masked.groupby("patient_id"):
            expected = g.Y_obs.ffill().shift().fillna(0).to_numpy()
            np.testing.assert_array_equal(expected, g.last_Y)

    def test_combinatorial_mean(self):
        cases = [
            np.array([0.1, 0.2, 0.5, 0.9]),
            np.array([0.0, 0.0, 0.0]),
            np.array([1.0, 1.0, 1.0]),
            np.array([0.0, 0.5, 1.0]),
            np.array([0.5]),
            np.array([]),
        ]

        rng = np.random.default_rng(42)
        cases.extend(rng.uniform(0, 1, size=n) for n in range(2, 13))

        for x in cases:
            for n in range(len(x) + 2):
                with self.subTest(n_intervals=len(x), n_screenings=n):
                    expected = np.mean([np.prod(s) for s in combinations(x, min(n, len(x)))])
                    self.assertAlmostEqual(average_no_detection(x, n), expected, places=12)

        self.assertEqual(average_no_detection([], 4), 1)

    def test_screening_schedules(self):
        p = self.panel.copy()
        p["pY"] = 0.2

        matrix = np.stack([probabilities_for_patient(g, 2) for _, g in p.groupby("patient_id")])

        self.assertEqual(matrix.shape[1], 12)
        self.assertTrue(np.isfinite(matrix).all())
        self.assertTrue(((matrix >= 0) & (matrix <= 1)).all())

        full = p.loc[p.t_max_h.eq(120)]
        self.assertFalse(full.empty)
        full = full.groupby("patient_id").get_group(full.patient_id.iloc[0])

        observed = probabilities_for_patient(full, 2).reshape(4, 3)[:, 2]
        expected = 1 - 0.8 ** (5 * np.arange(1, 5))

        np.testing.assert_allclose(observed, expected, atol=1e-12)

        p["pY"] = 0.0
        for _, g in p.groupby("patient_id"):
            np.testing.assert_allclose(probabilities_for_patient(g, 2), 0.0)

    def test_scipy_paired_bootstrap(self):
        base = np.random.default_rng(42).uniform(0.1, 0.6, size=(257, 1))
        offsets = np.arange(12) * 0.02
        matrix = base + offsets

        with TemporaryDirectory() as tmp:
            with (
                patch.multiple(a, N_BOOT=100, BOOT_BATCH=25, SEED=2026),
                patch.object(a, "pause_check", return_value=None),
            ):
                summary, replicates, gain = a.bootstrap_schedules(matrix, Path(tmp))

        boot = replicates.to_numpy(dtype=float)

        self.assertEqual(boot.shape, (100, 12))
        self.assertEqual(len(summary), 12)
        self.assertEqual(len(gain), 9)

        np.testing.assert_allclose(summary["p_detect"].to_numpy(), matrix.mean(axis=0), atol=1e-12)

        np.testing.assert_allclose(
            summary["ci_low"].to_numpy(), np.quantile(boot, 0.025, axis=0), atol=1e-12
        )

        np.testing.assert_allclose(
            summary["ci_high"].to_numpy(), np.quantile(boot, 0.975, axis=0), atol=1e-12
        )

        np.testing.assert_allclose(
            boot[:, 1:] - boot[:, :1], np.broadcast_to(offsets[1:], (100, 11)), atol=1e-12
        )

        np.testing.assert_allclose(gain["delta_detect"], 0.06, atol=1e-12)
        np.testing.assert_allclose(gain["ci_low"], 0.06, atol=1e-12)
        np.testing.assert_allclose(gain["ci_high"], 0.06, atol=1e-12)

    def test_bootstrap_checkpoints(self):
        matrix = np.random.default_rng(42).uniform(0, 1, size=(30, 12))

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)

            with (
                patch.multiple(a, N_BOOT=40, BOOT_BATCH=10, SEED=2026),
                patch.object(a, "pause_check", return_value=None),
            ):
                original = a.bootstrap_schedules(matrix, folder)

                checkpoints = sorted(folder.glob("bootstrap_scipy_batches/*/*.pkl"))
                self.assertEqual(len(checkpoints), 4)

                with patch.object(
                    a, "bootstrap", side_effect=AssertionError("Unexpected bootstrap recalculation")
                ):
                    resumed = a.bootstrap_schedules(matrix, folder)

                for expected, observed in zip(original, resumed):
                    pd.testing.assert_frame_equal(expected, observed)

                checkpoints[-1].unlink()

                with patch.object(a, "bootstrap", wraps=a.bootstrap) as mocked:
                    recovered = a.bootstrap_schedules(matrix, folder)
                    self.assertEqual(mocked.call_count, 1)

                for expected, observed in zip(original, recovered):
                    pd.testing.assert_frame_equal(expected, observed)

    def test_outcome_with_mock_posterior(self):
        p = self.panel
        rng = np.random.default_rng(8)

        states = np.clip(
            0.25 + 0.4 * p.Y_obs.fillna(0.5).to_numpy() + rng.normal(0, 0.2, len(p)), 0.02, 0.98
        )

        post = p[["patient_id", "bin_index"]].assign(p_state1=states, p_state2=1 - states)

        attached, checks = attach_posterior(p, post)
        predicted, result, levels = fit_outcome(attached)

        self.assertTrue(result.converged)
        self.assertEqual(result.cov_type, "cluster")
        self.assertTrue(predicted.pY.between(0, 1).all())

        circ, curve, _ = analyse_circadian_component(attached, result, levels=levels, n_draws=100)

        self.assertEqual(len(circ), 1)
        self.assertGreater(len(curve), 90)

    def test_masked_validation_metrics(self):
        y = np.array([0, 1, 0, 1, 1, 0])
        p = np.array([0.1, 0.7, 0.4, 0.4, 0.9, 0.2])

        expected_auc = 8.5 / 9
        expected_brier = np.mean((y - p) ** 2)
        expected_log_loss = -np.mean(y * np.log(p) + (1 - y) * np.log1p(-p))

        self.assertAlmostEqual(roc_auc_score(y, p), expected_auc, places=12)
        self.assertAlmostEqual(brier_score_loss(y, p), expected_brier, places=12)
        self.assertAlmostEqual(log_loss(y, p, labels=[0, 1]), expected_log_loss, places=12)

        self.assertAlmostEqual(roc_auc_score([0, 1], [0.1, 0.9]), 1.0)
        self.assertAlmostEqual(roc_auc_score([0, 1], [0.5, 0.5]), 0.5)
        self.assertAlmostEqual(brier_score_loss([0, 1], [0, 1]), 0.0)
        self.assertTrue(np.isfinite(log_loss([0, 1], [1, 0], labels=[0, 1])))

        held = pd.DataFrame(
            {
                "patient_id": [f"SYN-{i:04d}" for i in range(len(y))],
                "bin_index": np.zeros(len(y), dtype=int),
                "held_Y": y,
            }
        )

        predicted = held[["patient_id", "bin_index"]].assign(pY=p)

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)

            with (
                patch.object(a, "PRIVATE", folder, create=True),
                patch.object(a, "make_masked_panel", return_value=(self.panel, held)),
                patch.object(a, "fit_hmm", return_value=(None, None)),
                patch.object(a, "attach_posterior", return_value=(self.panel, {})),
                patch.object(a, "fit_outcome", return_value=(predicted, None, None)),
            ):
                metrics = a.masked_validation(self.panel).iloc[0]

            self.assertEqual(metrics["n_held_out"], len(y))
            self.assertAlmostEqual(metrics["positive_fraction"], y.mean())
            self.assertAlmostEqual(metrics["mean_predicted_probability"], p.mean())
            self.assertAlmostEqual(metrics["AUROC"], expected_auc)
            self.assertAlmostEqual(metrics["brier_score"], expected_brier)
            self.assertAlmostEqual(metrics["log_loss"], expected_log_loss)


if __name__ == "__main__":
    unittest.main()
