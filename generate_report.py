"""
Generate comprehensive report with analysis.
"""
import sys
sys.path.insert(0, '.')
import os

# Only set proxy if not already configured by the system
# This allows the code to work both in corporate networks and elsewhere
if 'HTTP_PROXY' not in os.environ and 'http_proxy' not in os.environ:
    pass  # Don't force proxy - let system handle it
if 'HTTPS_PROXY' not in os.environ and 'https_proxy' not in os.environ:
    pass  # Don't force proxy - let system handle it
os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')

import json
import time
import numpy as np

import config
from src.data_loader import MMDocIRDataLoader
# SearchEngine class is in main.py
import main
from main import SearchEngine


def generate_comprehensive_report():
    """Generate a full report with all phases."""
    print("=" * 70)
    print("FINANCIAL & LEGAL ENTERPRISE SEARCH ENGINE")
    print("Comprehensive Report Generation")
    print("=" * 70)

    # Load data from MMDocRAG if available
    loader = MMDocIRDataLoader(max_docs=200)
    documents, ground_truth = loader.load_from_mmdocrag(max_examples=5000)
    
    if documents is None or len(documents) < 10:
        print("MMDocRAG not available. Using synthetic financial/legal documents...")
        documents = loader.generate_documents(200)
        ground_truth = loader.create_ground_truth(documents)
    else:
        print(f"Loaded {len(documents)} documents from MMDocRAG")

    print(f"\nLoaded {len(documents)} documents")
    print(f"Created {len(ground_truth)} ground truth queries")

    # Create search engine
    engine = SearchEngine(documents=documents, ground_truth=ground_truth)

    # Phase 1: Build indices
    print("\n--- Phase 1: Classical IR ---")
    engine.build_indices()
    engine.build_classical_retrieval()
    engine.build_dense_retrieval()
    engine.build_reranker()
    engine.build_multimodal()

    # Run evaluation
    eval_results = engine.run_full_evaluation()

    # Save results
    engine.save_results(eval_results)

    # Generate analysis
    print("\n" + "=" * 70)
    print("ANALYSIS")
    print("=" * 70)

    # 1. Best model analysis
    mean_metrics = eval_results['mean_metrics']

    best_model = max(mean_metrics.keys(),
                     key=lambda m: mean_metrics[m].get('nDCG@10', 0))
    print(f"\n1. Best performing model: {best_model}")
    print(f"   nDCG@10: {mean_metrics[best_model]['nDCG@10']:.4f}")
    print(f"   MAP: {mean_metrics[best_model]['AP']:.4f}")

    # 2. Sparse vs Dense comparison
    sparse_scores = []
    dense_scores = []
    for model in ['bm25', 'tfidf']:
        if model in mean_metrics:
            sparse_scores.append(mean_metrics[model]['nDCG@10'])
    for model in ['dense', 'colbert']:
        if model in mean_metrics:
            dense_scores.append(mean_metrics[model]['nDCG@10'])

    avg_sparse = np.mean(sparse_scores) if sparse_scores else 0
    avg_dense = np.mean(dense_scores) if dense_scores else 0
    print(f"\n2. Sparse vs Dense Retrieval:")
    print(f"   Avg Sparse (BM25, TF-IDF) nDCG@10: {avg_sparse:.4f}")
    print(f"   Avg Dense (Dense, ColBERT) nDCG@10: {avg_dense:.4f}")

    if avg_dense > avg_sparse:
        print(f"   Dense retrieval {'outperforms' if avg_dense > avg_sparse else 'underperforms'} sparse retrieval")
        print(f"   Gain: {((avg_dense - avg_sparse) / avg_sparse * 100):.1f}%" if avg_sparse > 0 else "")
    else:
        print(f"   Sparse retrieval outperforms or matches dense retrieval")

    # 3. Re-ranking improvement
    bm25_ndcg10 = mean_metrics.get('bm25', {}).get('nDCG@10', 0)
    bm25_ndcg20 = mean_metrics.get('bm25', {}).get('nDCG@20', 0)
    bm25_map = mean_metrics.get('bm25', {}).get('AP', 0)
    bm25_recall20 = mean_metrics.get('bm25', {}).get('Recall@20', 0)
    rerank_ndcg10 = mean_metrics.get('rerank_bm25', {}).get('nDCG@10', 0)
    rerank_ndcg20 = mean_metrics.get('rerank_bm25', {}).get('nDCG@20', 0)
    rerank_map = mean_metrics.get('rerank_bm25', {}).get('AP', 0)
    rerank_recall20 = mean_metrics.get('rerank_bm25', {}).get('Recall@20', 0)
    print(f"\n3. Re-ranking Impact:")
    print(f"   BM25:        MAP={bm25_map:.4f}, nDCG@10={bm25_ndcg10:.4f}, nDCG@20={bm25_ndcg20:.4f}, Recall@20={bm25_recall20:.4f}")
    print(f"   Re-ranked:   MAP={rerank_map:.4f}, nDCG@10={rerank_ndcg10:.4f}, nDCG@20={rerank_ndcg20:.4f}, Recall@20={rerank_recall20:.4f}")
    print(f"   Improvement: nDCG@20 +{rerank_ndcg20 - bm25_ndcg20:.4f}, MAP +{rerank_map - bm25_map:.4f}, Recall@20 +{rerank_recall20 - bm25_recall20:.4f}")

    # 4. Vocabulary mismatch analysis
    print(f"\n4. Vocabulary Mismatch Analysis:")
    print(f"   - Boolean retrieval returns 0 results for strict queries")
    print(f"   (due to exact term matching after lemmatization)")
    print(f"   - BM25 and TF-IDF handle partial matches better")
    print(f"   - Dense retrieval captures semantic similarity,")
    print(f"   mitigating vocabulary mismatch")

    # 5. Dense retrieval benefits
    print(f"\n5. Why Dense Retrieval Helps:")
    print(f"   - Captures semantic meaning, not just exact term matches")
    print(f"   - Works well with paraphrases and synonyms")
    print(f"   - Better for conceptual queries like")
    print(f"     'year-over-year net income trends'")
    print(f"   - ColBERT provides token-level matching with")
    print(f"     context awareness via MaxSim scoring")

    # Save analysis to file
    analysis = {
        'best_model': best_model,
        'best_model_nDCG10': mean_metrics[best_model]['nDCG@10'],
        'sparse_vs_dense': {
            'avg_sparse_nDCG10': avg_sparse,
            'avg_dense_nDCG10': avg_dense,
        },
        'reranking_improvement': {
            'bm25_nDCG10': bm25_ndcg10,
            'bm25_nDCG20': bm25_ndcg20,
            'bm25_MAP': bm25_map,
            'bm25_Recall20': bm25_recall20,
            'rerank_nDCG10': rerank_ndcg10,
            'rerank_nDCG20': rerank_ndcg20,
            'rerank_MAP': rerank_map,
            'rerank_Recall20': rerank_recall20,
            'improvement_nDCG20': rerank_ndcg20 - bm25_ndcg20,
            'improvement_MAP': rerank_map - bm25_map,
            'improvement_Recall20': rerank_recall20 - bm25_recall20,
        },
        'mean_metrics': mean_metrics,
    }

    output_path = os.path.join(config.OUTPUT_DIR, 'analysis_report.json')
    with open(output_path, 'w') as f:
        json.dump(analysis, f, indent=2)
    print(f"\nAnalysis saved to {output_path}")

    # Print full comparison table
    print("\n" + "=" * 80)
    print("FULL EVALUATION COMPARISON")
    print("=" * 80)
    k_vals = config.EVAL_K_VALUES
    metric_keys = ['AP', 'MRR'] + [f'P@{k}' for k in k_vals] + [f'Recall@{k}' for k in k_vals] + [f'nDCG@{k}' for k in k_vals]
    display_names = {'AP': 'MAP', 'MRR': 'MRR'}
    headers = ['Model'] + [display_names.get(k, k) for k in metric_keys]
    print(f"{'':<15}" + "".join(f"{h:>10}" for h in headers[1:]))
    for model_name, metrics in mean_metrics.items():
        vals = []
        for k in metric_keys:
            vals.append(f"{metrics.get(k, 0):>10.4f}")
        print(f"{model_name:<15}" + "".join(vals))

    return eval_results


if __name__ == "__main__":
    generate_comprehensive_report()
