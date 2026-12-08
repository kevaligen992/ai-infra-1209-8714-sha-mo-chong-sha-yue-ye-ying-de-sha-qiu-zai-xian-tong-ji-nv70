import math
from collections import Counter
from typing import Sequence

from .contracts import (
    BatchEvalSummary,
    EvalStatusCode,
    QueryEvalMetrics,
    QueryEvalSample,
)


class DuneNdcgEvalService:
    """Computes NDCG@k, Recall@k, and MRR with explicit degenerate bucket tracking."""

    @staticmethod
    def _dcg_at_k(gains: Sequence[float], k: int) -> float:
        total = 0.0
        for rank_idx, gain in enumerate(gains[:k], start=1):
            if gain > 0.0:
                total += (math.pow(2.0, gain) - 1.0) / math.log2(rank_idx + 1.0)
        return total

    def evaluate_query(self, sample: QueryEvalSample, k: int) -> QueryEvalMetrics:
        if k <= 0:
            return QueryEvalMetrics(
                query_id=sample.query_id,
                status_code=EvalStatusCode.K_NON_POSITIVE,
                k=k,
                ndcg_at_k=0.0,
                recall_at_k=0.0,
                mrr=0.0,
                relevant_count=0,
                predicted_count=len(sample.predicted_camp_ids),
            )

        if not sample.relevance_grades:
            return QueryEvalMetrics(
                query_id=sample.query_id,
                status_code=EvalStatusCode.EMPTY_RELEVANT_SET,
                k=k,
                ndcg_at_k=0.0,
                recall_at_k=0.0,
                mrr=0.0,
                relevant_count=0,
                predicted_count=len(sample.predicted_camp_ids),
            )

        positive_rels = {
            cid: grade
            for cid, grade in sample.relevance_grades.items()
            if math.isfinite(grade) and grade > 0.0
        }
        if not positive_rels:
            return QueryEvalMetrics(
                query_id=sample.query_id,
                status_code=EvalStatusCode.ALL_NEGATIVE_BUCKET,
                k=k,
                ndcg_at_k=0.0,
                recall_at_k=0.0,
                mrr=0.0,
                relevant_count=0,
                predicted_count=len(sample.predicted_camp_ids),
            )

        if not sample.predicted_camp_ids:
            return QueryEvalMetrics(
                query_id=sample.query_id,
                status_code=EvalStatusCode.EMPTY_PREDICTIONS,
                k=k,
                ndcg_at_k=0.0,
                recall_at_k=0.0,
                mrr=0.0,
                relevant_count=len(positive_rels),
                predicted_count=0,
            )

        # Deduplicate predictions while preserving rank order so repeated IDs cannot inflate Recall or DCG
        deduped_preds: list[str] = []
        seen: set[str] = set()
        for cid in sample.predicted_camp_ids:
            if cid not in seen:
                seen.add(cid)
                deduped_preds.append(cid)

        top_k_preds = deduped_preds[:k]
        pred_gains = [positive_rels.get(cid, 0.0) for cid in top_k_preds]
        ideal_gains = sorted(positive_rels.values(), reverse=True)

        dcg = self._dcg_at_k(pred_gains, k)
        idcg = self._dcg_at_k(ideal_gains, k)
        ndcg = (dcg / idcg) if idcg > 0.0 else 0.0

        hits_in_k = sum(1 for cid in top_k_preds if cid in positive_rels)
        recall = hits_in_k / len(positive_rels)

        mrr = 0.0
        for rank_idx, cid in enumerate(deduped_preds, start=1):
            if cid in positive_rels:
                mrr = 1.0 / rank_idx
                break

        return QueryEvalMetrics(
            query_id=sample.query_id,
            status_code=EvalStatusCode.OK,
            k=k,
            ndcg_at_k=round(ndcg, 8),
            recall_at_k=round(recall, 8),
            mrr=round(mrr, 8),
            relevant_count=len(positive_rels),
            predicted_count=len(sample.predicted_camp_ids),
        )

    def evaluate_batch(
        self, samples: Sequence[QueryEvalSample], k: int = 5
    ) -> BatchEvalSummary:
        if not samples:
            return BatchEvalSummary(
                k=k,
                total_queries=0,
                valid_queries=0,
                mean_ndcg=0.0,
                mean_recall=0.0,
                mean_mrr=0.0,
                degenerate_counts={},
                per_query=(),
            )

        results = [self.evaluate_query(sample, k) for sample in samples]
        status_counts = Counter(r.status_code for r in results)
        valid_results = [r for r in results if r.status_code == EvalStatusCode.OK]

        if valid_results:
            mean_ndcg = round(math.fsum(r.ndcg_at_k for r in valid_results) / len(valid_results), 8)
            mean_recall = round(math.fsum(r.recall_at_k for r in valid_results) / len(valid_results), 8)
            mean_mrr = round(math.fsum(r.mrr for r in valid_results) / len(valid_results), 8)
        else:
            mean_ndcg = 0.0
            mean_recall = 0.0
            mean_mrr = 0.0

        degenerate = {
            code: count
            for code, count in sorted(status_counts.items())
            if code != EvalStatusCode.OK
        }
        return BatchEvalSummary(
            k=k,
            total_queries=len(results),
            valid_queries=len(valid_results),
            mean_ndcg=mean_ndcg,
            mean_recall=mean_recall,
            mean_mrr=mean_mrr,
            degenerate_counts=degenerate,
            per_query=tuple(results),
        )
