"""
Phase 4: Evaluation Module
Implements metrics: Precision@k, Recall, MAP, MRR, nDCG
"""
import math
import numpy as np
from collections import defaultdict


class Evaluator:
    """
    Evaluation metrics for information retrieval systems.
    """

    @staticmethod
    def precision_at_k(relevant_docs: set, retrieved_docs: list, k: int) -> float:
        """
        Precision@k: Fraction of top-k retrieved documents that are relevant.

        Args:
            relevant_docs: Set of relevant document IDs
            retrieved_docs: List of (doc_id, score) tuples, ranked
            k: Number of top documents to consider

        Returns:
            Precision@k score
        """
        if k == 0:
            return 0.0

        top_k = retrieved_docs[:k]
        relevant_in_top_k = sum(1 for doc_id, _ in top_k if doc_id in relevant_docs)
        return relevant_in_top_k / k

    @staticmethod
    def recall(relevant_docs: set, retrieved_docs: list) -> float:
        """
        Recall: Fraction of relevant documents that are retrieved.

        Args:
            relevant_docs: Set of relevant document IDs
            retrieved_docs: List of (doc_id, score) tuples

        Returns:
            Recall score
        """
        if not relevant_docs:
            return 0.0

        retrieved_ids = {doc_id for doc_id, _ in retrieved_docs}
        relevant_retrieved = relevant_docs & retrieved_ids
        return len(relevant_retrieved) / len(relevant_docs)

    @staticmethod
    def recall_at_k(relevant_docs: set, retrieved_docs: list, k: int) -> float:
        """Recall@k: Fraction of relevant documents in top-k."""
        if not relevant_docs:
            return 0.0

        top_k_ids = {doc_id for doc_id, _ in retrieved_docs[:k]}
        relevant_retrieved = relevant_docs & top_k_ids
        return len(relevant_retrieved) / len(relevant_docs)

    @staticmethod
    def average_precision(relevant_docs: set, retrieved_docs: list) -> float:
        """
        Average Precision (AP): Average of precision values at each
        relevant document position.

        Args:
            relevant_docs: Set of relevant document IDs
            retrieved_docs: List of (doc_id, score) tuples, ranked

        Returns:
            Average Precision score
        """
        if not relevant_docs:
            return 0.0

        precisions = []
        relevant_count = 0

        for i, (doc_id, _) in enumerate(retrieved_docs):
            if doc_id in relevant_docs:
                relevant_count += 1
                precision_at_i = relevant_count / (i + 1)
                precisions.append(precision_at_i)

        if not precisions:
            return 0.0

        return sum(precisions) / len(precisions)

    @staticmethod
    def mean_average_precision(queries_relevance: dict,
                                queries_results: dict) -> float:
        """
        MAP: Mean Average Precision across multiple queries.

        Args:
            queries_relevance: {query: set of relevant doc_ids}
            queries_results: {query: list of (doc_id, score) tuples}

        Returns:
            MAP score
        """
        aps = []
        for query in queries_relevance:
            relevant = queries_relevance[query]
            results = queries_results.get(query, [])
            ap = Evaluator.average_precision(relevant, results)
            aps.append(ap)

        return sum(aps) / len(aps) if aps else 0.0

    @staticmethod
    def mean_reciprocal_rank(relevant_docs: set, retrieved_docs: list) -> float:
        """
        MRR: Mean Reciprocal Rank.
        For a single query, returns the reciprocal of the rank of the
        first relevant document.

        Args:
            relevant_docs: Set of relevant document IDs
            retrieved_docs: List of (doc_id, score) tuples, ranked

        Returns:
            MRR score (reciprocal rank for single query)
        """
        if not relevant_docs:
            return 0.0

        for rank, (doc_id, _) in enumerate(retrieved_docs, 1):
            if doc_id in relevant_docs:
                return 1.0 / rank

        return 0.0  # No relevant document found

    @staticmethod
    def mean_mrr(queries_relevance: dict, queries_results: dict) -> float:
        """
        Mean Reciprocal Rank across multiple queries.
        """
        mrrs = []
        for query in queries_relevance:
            relevant = queries_relevance[query]
            results = queries_results.get(query, [])
            mrr = Evaluator.mean_reciprocal_rank(relevant, results)
            mrrs.append(mrr)

        return sum(mrrs) / len(mrrs) if mrrs else 0.0

    @staticmethod
    def discounted_cumulative_gain(relevant_docs: set,
                                    retrieved_docs: list,
                                    k: int = None) -> float:
        """
        DCG: Discounted Cumulative Gain.

        Args:
            relevant_docs: Set of relevant document IDs
            retrieved_docs: List of (doc_id, score) tuples, ranked
            k: Truncate at k documents (None for all)

        Returns:
            DCG score
        """
        if k is not None:
            retrieved_docs = retrieved_docs[:k]

        dcg = 0.0
        for i, (doc_id, _) in enumerate(retrieved_docs):
            relevance = 1 if doc_id in relevant_docs else 0
            if i == 0:
                dcg += relevance
            else:
                dcg += relevance / math.log2(i + 2)

        return dcg

    @staticmethod
    def ideal_dcg(relevant_docs: set, k: int = None) -> float:
        """
        IDCG: Ideal DCG (best possible DCG).
        """
        # Ideal ranking: all relevant docs first
        relevant_list = [(doc_id, 1.0) for doc_id in relevant_docs]
        return Evaluator.discounted_cumulative_gain(relevant_docs, relevant_list, k)

    @staticmethod
    def ndcg_at_k(relevant_docs: set, retrieved_docs: list, k: int) -> float:
        """
        nDCG@k: Normalized Discounted Cumulative Gain.

        Args:
            relevant_docs: Set of relevant document IDs
            retrieved_docs: List of (doc_id, score) tuples, ranked
            k: Number of top documents to consider

        Returns:
            nDCG@k score
        """
        if not relevant_docs:
            return 0.0

        dcg = Evaluator.discounted_cumulative_gain(relevant_docs, retrieved_docs, k)
        idcg = Evaluator.ideal_dcg(relevant_docs, k)

        if idcg == 0:
            return 0.0

        return dcg / idcg

    @staticmethod
    def mean_ndcg(queries_relevance: dict, queries_results: dict,
                  k_values: list = None) -> dict:
        """
        Mean nDCG across multiple queries.

        Returns:
            Dictionary of {k: mean_nDCG@k}
        """
        if k_values is None:
            k_values = [1, 5, 10, 20]

        results = {}
        for k in k_values:
            ndcgs = []
            for query in queries_relevance:
                relevant = queries_relevance[query]
                results_query = queries_results.get(query, [])
                ndcg = Evaluator.ndcg_at_k(relevant, results_query, k)
                ndcgs.append(ndcg)
            results[f'nDCG@{k}'] = sum(ndcgs) / len(ndcgs) if ndcgs else 0.0

        return results

    @staticmethod
    def evaluate_all(relevant_docs: set, retrieved_docs: list,
                     k_values: list = None) -> dict:
        """
        Compute all metrics for a single query.

        Returns:
            Dictionary with all metrics
        """
        if k_values is None:
            k_values = [1, 5, 10, 20]

        metrics = {}

        # Precision@k
        for k in k_values:
            metrics[f'P@{k}'] = Evaluator.precision_at_k(relevant_docs, retrieved_docs, k)

        # Recall
        metrics['Recall'] = Evaluator.recall(relevant_docs, retrieved_docs)

        # Recall@k
        for k in k_values:
            metrics[f'Recall@{k}'] = Evaluator.recall_at_k(relevant_docs, retrieved_docs, k)

        # MAP
        metrics['AP'] = Evaluator.average_precision(relevant_docs, retrieved_docs)

        # MRR
        metrics['MRR'] = Evaluator.mean_reciprocal_rank(relevant_docs, retrieved_docs)

        # nDCG@k
        for k in k_values:
            metrics[f'nDCG@{k}'] = Evaluator.ndcg_at_k(relevant_docs, retrieved_docs, k)

        return metrics

    @staticmethod
    def evaluate_queries(queries_relevance: dict, queries_results: dict,
                         k_values: list = None) -> dict:
        """
        Evaluate multiple queries and return aggregated metrics.

        Args:
            queries_relevance: {query_id: set of relevant doc_ids}
            queries_results: {query_id: list of (doc_id, score) tuples}
            k_values: List of k values for k-based metrics

        Returns:
            Dictionary with mean metrics across all queries
        """
        if k_values is None:
            k_values = [1, 5, 10, 20]

        all_metrics = defaultdict(list)

        # Get all possible metric keys from a test evaluation
        test_keys = Evaluator.evaluate_all(set(), [], k_values).keys()

        for query in queries_relevance:
            relevant = queries_relevance[query]
            results = queries_results.get(query, [])

            metrics = Evaluator.evaluate_all(relevant, results, k_values)
            for key, value in metrics.items():
                all_metrics[key].append(value)

        # Compute means - ensure all keys are present
        mean_metrics = {}
        for key in test_keys:
            values = all_metrics.get(key, [])
            mean_metrics[key] = sum(values) / len(values) if values else 0.0

        return mean_metrics

    @staticmethod
    def compare_models(model_results: dict, ground_truth: dict,
                       k_values: list = None) -> dict:
        """
        Compare multiple retrieval models.

        Args:
            model_results: {model_name: {query_id: list of (doc_id, score)}}
            ground_truth: {query_id: set of relevant doc_ids}
            k_values: List of k values

        Returns:
            Comparison report
        """
        if k_values is None:
            k_values = [1, 5, 10, 20]

        comparison = {}
        for model_name, results in model_results.items():
            metrics = Evaluator.evaluate_queries(ground_truth, results, k_values)
            comparison[model_name] = metrics

        return comparison

    @staticmethod
    def statistical_significance(metrics_a: dict, metrics_b: dict,
                                  queries_a: dict, queries_b: dict) -> dict:
        """
        Compute statistical significance using approximate t-test.
        """
        from scipy import stats

        all_query_metrics = defaultdict(list)
        significance = {}

        # Collect per-query metrics
        for query in queries_a:
            relevant = queries_a[query]
            results_a = queries_a.get(query, [])
            results_b = queries_b.get(query, [])

            ap_a = Evaluator.average_precision(relevant, results_a)
            ap_b = Evaluator.average_precision(relevant, results_b)
            mrr_a = Evaluator.mean_reciprocal_rank(relevant, results_a)
            mrr_b = Evaluator.mean_reciprocal_rank(relevant, results_b)

            all_query_metrics['AP'].append((ap_a, ap_b))
            all_query_metrics['MRR'].append((mrr_a, mrr_b))

        for metric, pairs in all_query_metrics.items():
            a_scores = [p[0] for p in pairs]
            b_scores = [p[1] for p in pairs]

            t_stat, p_value = stats.ttest_rel(a_scores, b_scores)
            significance[metric] = {
                't_statistic': float(t_stat),
                'p_value': float(p_value),
                'significant': p_value < 0.05,
            }

        return significance


def generate_evaluation_report(ground_truth: dict, model_results: dict,
                               output_path: str = None) -> str:
    """
    Generate a formatted evaluation report.
    """
    from tabulate import tabulate

    k_values = [1, 5, 10, 20]
    comparison = Evaluator.compare_models(model_results, ground_truth, k_values)

    # Build report
    headers = ['Model', 'MAP', 'MRR'] + [f'P@{k}' for k in k_values] + [f'nDCG@{k}' for k in k_values]
    rows = []

    for model_name, metrics in comparison.items():
        row = [
            model_name,
            f"{metrics['AP']:.4f}",
            f"{metrics['MRR']:.4f}",
        ]
        for k in k_values:
            row.append(f"{metrics[f'P@{k}']:.4f}")
        for k in k_values:
            row.append(f"{metrics[f'nDCG@{k}']:.4f}")
        rows.append(row)

    report = f"""
{'='*80}
ENTERPRISE SEARCH ENGINE - EVALUATION REPORT
{'='*80}

{tabulate(rows, headers=headers, tablefmt='grid')}

{'='*80}
Legend:
  - MAP: Mean Average Precision
  - MRR: Mean Reciprocal Rank
  - P@k: Precision at k
  - nDCG@k: Normalized Discounted Cumulative Gain at k

{'='*80}
"""

    if output_path:
        with open(output_path, 'w') as f:
            f.write(report)
        print(f"Report saved to {output_path}")

    print(report)
    return report


if __name__ == "__main__":
    # Quick self-test
    print("Evaluation Module loaded.")
    print("Metrics: Precision@k, Recall, MAP, MRR, nDCG")

    # Quick test
    relevant = {'doc1', 'doc3', 'doc5'}
    results = [('doc1', 0.9), ('doc2', 0.8), ('doc3', 0.7),
               ('doc4', 0.6), ('doc5', 0.5), ('doc6', 0.4)]

    metrics = Evaluator.evaluate_all(relevant, results, [1, 3, 5])
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
