import unittest

from dune_camp_rank.dune_ndcg_eval import (
    DuneNdcgEvalService,
    EvalStatusCode,
    QueryEvalSample,
)


class TestDuneNdcgEval(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = DuneNdcgEvalService()

    def test_perfect_ranking_achieves_ndcg_recall_mrr_one(self) -> None:
        sample = QueryEvalSample(
            query_id="Q-PERF",
            predicted_camp_ids=("C1", "C2", "C3"),
            relevance_grades={"C1": 3.0, "C2": 2.0, "C3": 1.0},
        )
        m = self.svc.evaluate_query(sample, k=3)
        self.assertEqual(m.status_code, EvalStatusCode.OK)
        self.assertAlmostEqual(m.ndcg_at_k, 1.0, places=7)
        self.assertAlmostEqual(m.recall_at_k, 1.0, places=7)
        self.assertAlmostEqual(m.mrr, 1.0, places=7)

    def test_empty_relevant_set_returns_explicit_zero_status(self) -> None:
        sample = QueryEvalSample(
            query_id="Q-EMPTY-REL",
            predicted_camp_ids=("C1", "C2"),
            relevance_grades={},
        )
        m = self.svc.evaluate_query(sample, k=5)
        self.assertEqual(m.status_code, EvalStatusCode.EMPTY_RELEVANT_SET)
        self.assertEqual(m.ndcg_at_k, 0.0)
        self.assertEqual(m.recall_at_k, 0.0)
        self.assertEqual(m.mrr, 0.0)

    def test_empty_predictions_returns_explicit_zero_status(self) -> None:
        sample = QueryEvalSample(
            query_id="Q-EMPTY-PRED",
            predicted_camp_ids=(),
            relevance_grades={"C1": 3.0, "C2": 1.0},
        )
        m = self.svc.evaluate_query(sample, k=5)
        self.assertEqual(m.status_code, EvalStatusCode.EMPTY_PREDICTIONS)
        self.assertEqual(m.ndcg_at_k, 0.0)
        self.assertEqual(m.recall_at_k, 0.0)
        self.assertEqual(m.mrr, 0.0)

    def test_all_negative_or_zero_relevance_bucket_returns_explicit_status(self) -> None:
        sample = QueryEvalSample(
            query_id="Q-ALL-NEG",
            predicted_camp_ids=("C1", "C2"),
            relevance_grades={"C1": 0.0, "C2": -2.0},
        )
        m = self.svc.evaluate_query(sample, k=5)
        self.assertEqual(m.status_code, EvalStatusCode.ALL_NEGATIVE_BUCKET)
        self.assertEqual(m.ndcg_at_k, 0.0)
        self.assertEqual(m.recall_at_k, 0.0)
        self.assertEqual(m.mrr, 0.0)

    def test_non_positive_k_and_duplicate_predictions_handled_safely(self) -> None:
        sample = QueryEvalSample(
            query_id="Q-DUP",
            predicted_camp_ids=("C1", "C1", "C2"),
            relevance_grades={"C1": 2.0, "C2": 1.0},
        )
        bad_k = self.svc.evaluate_query(sample, k=0)
        self.assertEqual(bad_k.status_code, EvalStatusCode.K_NON_POSITIVE)

        deduped = self.svc.evaluate_query(sample, k=2)
        self.assertEqual(deduped.status_code, EvalStatusCode.OK)
        self.assertAlmostEqual(deduped.recall_at_k, 1.0, places=7)

    def test_batch_summary_separates_valid_metrics_from_degenerate_counts(self) -> None:
        samples = [
            QueryEvalSample("Q1", ("C2", "C1"), {"C1": 3.0, "C2": 1.0}),
            QueryEvalSample("Q2", ("C1",), {}),
            QueryEvalSample("Q3", (), {"C1": 2.0}),
            QueryEvalSample("Q4", ("C1",), {"C1": 0.0}),
        ]
        summary = self.svc.evaluate_batch(samples, k=5)
        self.assertEqual(summary.total_queries, 4)
        self.assertEqual(summary.valid_queries, 1)
        self.assertEqual(
            summary.degenerate_counts,
            {
                EvalStatusCode.ALL_NEGATIVE_BUCKET: 1,
                EvalStatusCode.EMPTY_PREDICTIONS: 1,
                EvalStatusCode.EMPTY_RELEVANT_SET: 1,
            },
        )
        self.assertGreater(summary.mean_ndcg, 0.0)
        self.assertLess(summary.mean_ndcg, 1.0)


if __name__ == "__main__":
    unittest.main()
