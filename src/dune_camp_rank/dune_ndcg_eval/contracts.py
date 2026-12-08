from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence


class EvalStatusCode:
    OK = "OK"
    EMPTY_RELEVANT_SET = "EMPTY_RELEVANT_SET"
    EMPTY_PREDICTIONS = "EMPTY_PREDICTIONS"
    ALL_NEGATIVE_BUCKET = "ALL_NEGATIVE_BUCKET"
    K_NON_POSITIVE = "K_NON_POSITIVE"


@dataclass(frozen=True)
class QueryEvalSample:
    query_id: str
    predicted_camp_ids: tuple[str, ...]
    relevance_grades: dict[str, float]

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "QueryEvalSample":
        qid = str(raw.get("query_id") or "Q-UNNAMED")
        preds = tuple(str(x) for x in (raw.get("predicted_camp_ids") or ()))
        raw_rel = raw.get("relevance_grades") or {}
        rel = {str(k): float(v) for k, v in raw_rel.items()}
        return cls(query_id=qid, predicted_camp_ids=preds, relevance_grades=rel)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "predicted_camp_ids": list(self.predicted_camp_ids),
            "relevance_grades": dict(self.relevance_grades),
        }


@dataclass(frozen=True)
class QueryEvalMetrics:
    query_id: str
    status_code: str
    k: int
    ndcg_at_k: float
    recall_at_k: float
    mrr: float
    relevant_count: int
    predicted_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "status_code": self.status_code,
            "k": self.k,
            "ndcg_at_k": self.ndcg_at_k,
            "recall_at_k": self.recall_at_k,
            "mrr": self.mrr,
            "relevant_count": self.relevant_count,
            "predicted_count": self.predicted_count,
        }


@dataclass(frozen=True)
class BatchEvalSummary:
    k: int
    total_queries: int
    valid_queries: int
    mean_ndcg: float
    mean_recall: float
    mean_mrr: float
    degenerate_counts: dict[str, int] = field(default_factory=dict)
    per_query: tuple[QueryEvalMetrics, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "total_queries": self.total_queries,
            "valid_queries": self.valid_queries,
            "mean_ndcg": self.mean_ndcg,
            "mean_recall": self.mean_recall,
            "mean_mrr": self.mean_mrr,
            "degenerate_counts": dict(self.degenerate_counts),
            "per_query": [q.to_dict() for q in self.per_query],
        }


def parse_eval_samples(raw_items: Sequence[Mapping[str, Any]]) -> list[QueryEvalSample]:
    return [QueryEvalSample.from_dict(item) for item in raw_items]
