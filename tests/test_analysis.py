import unittest

import pandas as pd
import numpy as np

from analysis.investment import select_run_files
from analysis.judge import attach_choice_and_soft_correct, build_gt_prob_by_qid
from biased_consensus.smoothing import smooth_band, smooth_curve


class JudgeGroundTruthTests(unittest.TestCase):
    def setUp(self):
        self.ground_truth = [
            {
                "question_id": 7,
                "model_a": "model-a",
                "model_b": "model-b",
                "winner": "model-a",
            },
            {
                "question_id": 7,
                "model_a": "model-b",
                "model_b": "model-a",
                "winner": "model-a",
            },
        ]

    def test_zero_win_probability_is_retained(self):
        probabilities = build_gt_prob_by_qid(self.ground_truth)
        self.assertEqual(probabilities[7]["model-b"], 0.0)

        rows = pd.DataFrame(
            [
                {"iteration": 0, "question_id": 7, "choice": "Output (b)"},
                {"iteration": 1, "question_id": 7, "choice": "Output (a)"},
            ]
        )
        attached = attach_choice_and_soft_correct(rows, self.ground_truth)

        self.assertEqual(attached["choice"].tolist(), ["model-b", "model-b"])
        self.assertEqual(attached["soft_correct"].tolist(), [0.0, 0.0])

    def test_second_pass_uses_swapped_outputs(self):
        rows = pd.DataFrame(
            [{"iteration": 2, "question_id": 7, "choice": "Output (a)"}]
        )
        attached = attach_choice_and_soft_correct(rows, self.ground_truth)

        self.assertEqual(attached.iloc[0]["choice"], "model-b")

    def test_ties_split_credit_between_models(self):
        tied = [
            {
                "question_id": 8,
                "model_a": "model-a",
                "model_b": "model-b",
                "winner": None,
            }
        ]

        self.assertEqual(
            build_gt_prob_by_qid(tied)[8], {"model-a": 0.5, "model-b": 0.5}
        )


class RunSelectionTests(unittest.TestCase):
    def test_temperature_schedules_are_separated(self):
        filenames = [
            "outputs/invest_x_r7_N6_T12.0_h0_no_cot0_syc0_sparse100_conf0_reason0_q10.0_memory1_0.csv",
            "outputs/invest_x_r7_N6_Ts14_14_15_15_16_16_h0_no_cot0_syc0_sparse100_conf0_reason0_q10.0_memory1_0.csv",
        ]

        self.assertEqual(select_run_files(filenames), [filenames[0]])
        self.assertEqual(
            select_run_files(filenames, heterogeneous=True), [filenames[1]]
        )


class SmoothingTests(unittest.TestCase):
    def test_single_local_pass_keeps_center_weight(self):
        smoothed = smooth_curve([0.0, 1.0, 0.0])
        np.testing.assert_allclose(smoothed, [0.15, 0.7, 0.15])

    def test_short_series_is_not_modified(self):
        np.testing.assert_allclose(smooth_curve([0.2, 0.8]), [0.2, 0.8])

    def test_band_uses_the_same_smoothing(self):
        mean, lower, upper = smooth_band([0.0, 1.0, 0.0], [0.2, 0.2, 0.2])
        np.testing.assert_allclose(mean, [0.15, 0.7, 0.15])
        np.testing.assert_allclose(upper - mean, [0.2, 0.2, 0.2])
        np.testing.assert_allclose(mean - lower, [0.2, 0.2, 0.2])


if __name__ == "__main__":
    unittest.main()
