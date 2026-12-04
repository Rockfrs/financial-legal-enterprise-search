"""
Main Pipeline: Financial & Legal Enterprise Search Engine
==========================================================
Orchestrates all phases of the retrieval system:

Phase 1: Classical IR (Preprocessing, Indexing, Boolean/TF-IDF/BM25)
Phase 2: Dense Retrieval (Sentence-BERT, ColBERT, cosine/dot-product)
Phase 3: Re-ranking (Cross-encoder two-stage pipeline)
Phase 4: Evaluation (Precision@k, Recall, MAP, MRR, nDCG)
Phase 5: Multimodal Extension (Text + Image retrieval with fusion)

Usage:
    python main.py  # Run full pipeline with all evaluations
"""
import os
import sys
import json
import time
import argparse
import traceback
from datetime import datetime

import numpy as np

# Only set proxy if not already configured by the system
# This allows the code to work both in corporate networks and elsewhere
if 'HTTP_PROXY' not in os.environ and 'http_proxy' not in os.environ:
    pass  # Don't force proxy - let system handle it
if 'HTTPS_PROXY' not in os.environ and 'https_proxy' not in os.environ:
    pass  # Don't force proxy - let system handle it
os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')

import config
from src.preprocessing import TextPreprocessor
from src.indexing import IndexManager
from src.classical_retrieval import (
    BooleanRetriever, TFIDFRetriever, BM25Retriever, RetrievalPipeline
)
from src.dense_retrieval import (
    DenseRetriever, ColBERTRetriever, DenseRetrievalComparison
)
from src.reranker import (
    Reranker, TwoStageRetrievalPipeline
)
from src.evaluation import Evaluator, generate_evaluation_report
from src.multimodal import (
    MultimodalEmbedder, MultimodalRetriever,
    create_synthetic_multimodal_documents
)
from src.data_loader import load_data, MMDocIRDataLoader


class SearchEngine:
    """
    Main search engine class that orchestrates all retrieval components.
    """

    def __init__(self, documents=None, ground_truth=None):
        self.documents = documents
        self.ground_truth = ground_truth
        self.index_manager = None

        # Retrievers (initialized lazily)
        self.classical_pipeline = None
        self.dense_comparison = None
        self.reranker = None
        self.multimodal_retriever = None

        # Timing info
        self.timings = {}

    def build_indices(self):
        """Phase 1: Build inverted and positional indices."""
        print("\n" + "=" * 60)
        print("PHASE 1: Building Classical IR Indices")
        print("=" * 60)

        t0 = time.time()

        # Create preprocessor
        self.preprocessor = TextPreprocessor(
            use_stemming=False,
            use_lemmatization=True,
            custom_stopwords=config.CUSTOM_STOPWORDS,
        )

        # Create and populate index manager
        self.index_manager = IndexManager(self.preprocessor)
        self.index_manager.index_documents(self.documents)

        # Save indices
        self.index_manager.save(config.DATA_DIR)

        self.timings['indexing'] = time.time() - t0
        print(f"\nIndexing completed in {self.timings['indexing']:.2f}s")

    def build_classical_retrieval(self):
        """Initialize classical retrieval models."""
        if self.index_manager is None:
            self.build_indices()

        print("\n" + "=" * 60)
        print("PHASE 1: Initializing Classical Retrieval Models")
        print("=" * 60)

        t0 = time.time()
        self.classical_pipeline = RetrievalPipeline(self.index_manager)
        self.timings['classical_init'] = time.time() - t0
        print(f"Classical retrieval initialized in {self.timings['classical_init']:.2f}s")

    def build_dense_retrieval(self):
        """Phase 2: Initialize dense retrieval models."""
        print("\n" + "=" * 60)
        print("PHASE 2: Initializing Dense Retrieval Models")
        print("=" * 60)

        t0 = time.time()
        try:
            self.dense_comparison = DenseRetrievalComparison(self.index_manager)
            self.dense_comparison.encode_all()
            self.timings['dense_init'] = time.time() - t0
            print(f"Dense retrieval initialized in {self.timings['dense_init']:.2f}s")
        except Exception as e:
            print(f"Dense retrieval failed: {e}")
            self.timings['dense_init'] = time.time() - t0
            self.timings['dense_error'] = str(e)

    def build_reranker(self):
        """Phase 3: Initialize re-ranking pipeline."""
        print("\n" + "=" * 60)
        print("PHASE 3: Initializing Re-ranking Pipeline")
        print("=" * 60)

        t0 = time.time()
        try:
            self.reranker = TwoStageRetrievalPipeline(self.index_manager)
            self.timings['reranker_init'] = time.time() - t0
            print(f"Re-ranker initialized in {self.timings['reranker_init']:.2f}s")
        except Exception as e:
            print(f"Re-ranker initialization failed: {e}")
            self.timings['reranker_init'] = time.time() - t0

    def build_multimodal(self):
        """Phase 5: Initialize multimodal retrieval."""
        print("\n" + "=" * 60)
        print("PHASE 5: Initializing Multimodal Retrieval")
        print("=" * 60)

        t0 = time.time()
        try:
            # Create multimodal documents from existing documents
            from src.multimodal import MultimodalDocument

            mm_docs = []
            for doc in self.documents[:config.MAX_DOCS]:
                mm_doc = MultimodalDocument(
                    doc_id=doc.doc_id,
                    text=doc.text,
                    title=doc.title,
                    doc_type=doc.doc_type,
                    metadata=doc.metadata,
                )
                mm_docs.append(mm_doc)

            embedder = MultimodalEmbedder()
            self.multimodal_retriever = MultimodalRetriever(embedder)
            self.multimodal_retriever.add_documents(mm_docs)

            self.timings['multimodal_init'] = time.time() - t0
            print(f"Multimodal retrieval initialized in {self.timings['multimodal_init']:.2f}s")
        except Exception as e:
            print(f"Multimodal retrieval failed: {e}")
            self.timings['multimodal_init'] = time.time() - t0

    def search(self, query: str, models: list = None, k: int = 10) -> dict:
        """
        Search across all models.

        Args:
            query: Search query
            models: List of models to use ('boolean', 'tfidf', 'bm25', 'dense', 'rerank')
            k: Number of results

        Returns:
            Dictionary of {model_name: [(doc_id, score), ...]}
        """
        if models is None:
            models = ['bm25', 'tfidf', 'dense', 'rerank']

        results = {}

        if 'boolean' in models and self.classical_pipeline:
            results['boolean'] = self.classical_pipeline.search(query, 'boolean', k)

        if 'tfidf' in models and self.classical_pipeline:
            results['tfidf'] = self.classical_pipeline.search(query, 'tfidf', k)

        if 'bm25' in models and self.classical_pipeline:
            results['bm25'] = self.classical_pipeline.search(query, 'bm25', k)

        if 'dense' in models and self.dense_comparison:
            try:
                dense_results = self.dense_comparison.dense_retriever.retrieve(
                    query, k, similarity='cosine'
                )
                results['dense_cosine'] = dense_results
            except Exception as e:
                print(f"Dense retrieval error: {e}")

        if 'colbert' in models and self.dense_comparison:
            try:
                colbert_results = self.dense_comparison.colbert_retriever.retrieve(query, k)
                results['colbert'] = colbert_results
            except Exception as e:
                print(f"ColBERT retrieval error: {e}")

        if 'rerank' in models and self.reranker:
            try:
                pipeline_results = self.reranker.retrieve(query, k=k)
                results['reranked'] = pipeline_results['after_rerank']
                results['bm25_before_rerank'] = pipeline_results['before_rerank']
            except Exception as e:
                print(f"Re-ranking error: {e}")

        if 'multimodal' in models and self.multimodal_retriever:
            try:
                results['multimodal_text'] = self.multimodal_retriever.retrieve_text(query, k)
                results['multimodal_fused'] = self.multimodal_retriever.retrieve_fused(query, k)
                results['multimodal_late'] = self.multimodal_retriever.retrieve_late_fusion(query, k)
            except Exception as e:
                print(f"Multimodal retrieval error: {e}")

        return results

    def run_full_evaluation(self):
        """Run comprehensive evaluation across all models."""
        print("\n" + "=" * 60)
        print("PHASE 4: Running Full Evaluation")
        print("=" * 60)

        if not self.ground_truth:
            print("No ground truth available for evaluation.")
            return {}

        k_values = config.EVAL_K_VALUES
        all_results = {}
        all_query_results = {}

        # Model configurations
        model_configs = [
            ('boolean', 'boolean', ['boolean']),
            ('tfidf', 'tfidf', ['tfidf']),
            ('bm25', 'bm25', ['bm25']),
            ('dense', 'dense', ['dense']),
            ('rerank_bm25', 'bm25_rerank', ['bm25', 'rerank']),
        ]

        # Add ColBERT if available
        if self.dense_comparison:
            model_configs.append(('colbert', 'colbert', ['colbert']))

        for model_name, _, model_list in model_configs:
            print(f"\nEvaluating model: {model_name}")
            model_results = {}
            query_results = {}

            for qid, qinfo in self.ground_truth.items():
                query = qinfo['query']
                relevant_docs = qinfo['relevant_docs']

                try:
                    results = self.search(query, models=model_list, k=max(k_values))
                    # Map model_name to the result key used in search
                    result_key_map = {
                        'boolean': 'boolean',
                        'tfidf': 'tfidf',
                        'bm25': 'bm25',
                        'dense': 'dense_cosine',
                        'colbert': 'colbert',
                        'rerank_bm25': 'reranked',
                    }
                    result_key = result_key_map.get(model_name, model_name)
                    result_set = results.get(result_key, [])

                    query_results[qid] = result_set
                    model_results[qid] = Evaluator.evaluate_all(
                        relevant_docs, result_set, k_values
                    )
                except Exception as e:
                    print(f"  Error evaluating query {qid}: {e}")
                    query_results[qid] = []
                    model_results[qid] = Evaluator.evaluate_all(
                        relevant_docs, [], k_values
                    )

            all_results[model_name] = model_results
            all_query_results[model_name] = query_results

        # Compute mean metrics
        mean_metrics = {}
        for model_name, query_results in all_query_results.items():
            mean_metrics[model_name] = Evaluator.evaluate_queries(
                {qid: qinfo['relevant_docs'] for qid, qinfo in self.ground_truth.items()},
                query_results,
                k_values
            )

        # Print comparison
        print("\n" + "=" * 80)
        print("EVALUATION COMPARISON")
        print("=" * 80)

        headers = ['Model', 'MAP', 'MRR'] + [f'P@{k}' for k in k_values] + [f'nDCG@{k}' for k in k_values]
        rows = []
        for model_name, metrics in mean_metrics.items():
            row = [model_name]
            row.append(f"{metrics['AP']:.4f}")
            row.append(f"{metrics['MRR']:.4f}")
            for k in k_values:
                row.append(f"{metrics[f'P@{k}']:.4f}")
            for k in k_values:
                row.append(f"{metrics[f'nDCG@{k}']:.4f}")
            rows.append(row)

        try:
            from tabulate import tabulate
            print(tabulate(rows, headers=headers, tablefmt='grid'))
        except ImportError:
            # Manual formatting
            print()
            print(" | ".join(headers))
            print("-" * 100)
            for row in rows:
                print(" | ".join(row))

        return {
            'mean_metrics': mean_metrics,
            'per_query_metrics': all_results,
            'query_results': all_query_results,
        }

    def run_demo_queries(self):
        """Run example queries from the assignment."""
        print("\n" + "=" * 60)
        print("DEMO: Example Queries")
        print("=" * 60)

        all_queries = []
        for category, queries in config.EXAMPLE_QUERIES.items():
            all_queries.extend(queries)

        all_queries.extend(config.PHRASE_QUERIES)

        for query in all_queries:
            print(f"\n--- Query: {query} ---")
            results = self.search(query, k=config.TOP_K_CLASSICAL)

            for model, res in results.items():
                print(f"\n  {model}:")
                for i, (doc_id, score) in enumerate(res[:5]):
                    doc = self.index_manager.get_document(doc_id)
                    title = doc.title if doc else "Unknown"
                    print(f"    {i+1}. [{score:.4f}] {doc_id} - {title}")

    def run_phrase_query_demo(self):
        """Demonstrate phrase query using positional index."""
        print("\n" + "=" * 60)
        print("DEMO: Phrase Query Using Positional Index")
        print("=" * 60)

        phrase_queries = [
            "consolidated statements of cash flows",
            "indemnification obligations and breach",
        ]

        for phrase in phrase_queries:
            print(f"\n--- Phrase Query: '{phrase}' ---")
            tokens = self.preprocessor.preprocess(phrase, for_indexing=True)
            print(f"  Tokenized: {tokens}")

            # Use positional index for phrase query
            doc_ids = self.index_manager.positional_index.phrase_query(tokens)
            print(f"  Matching documents: {len(doc_ids)}")

            for doc_id in list(doc_ids)[:5]:
                doc = self.index_manager.get_document(doc_id)
                if doc:
                    print(f"    - {doc_id}: {doc.title}")

    def save_results(self, evaluation_results: dict, output_dir: str = None):
        """Save all results to output directory."""
        if output_dir is None:
            output_dir = config.OUTPUT_DIR

        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

        # Save evaluation results
        eval_path = os.path.join(output_dir, f"evaluation_results_{timestamp}.json")
        with open(eval_path, 'w') as f:
            # Convert sets to lists for JSON serialization
            serializable = self._make_serializable(evaluation_results)
            json.dump(serializable, f, indent=2, default=str)
        print(f"Results saved to {eval_path}")

        # Save individual query results
        for model_name, query_results in evaluation_results.get('query_results', {}).items():
            model_path = os.path.join(output_dir, f"results_{model_name}_{timestamp}.json")
            with open(model_path, 'w') as f:
                json.dump(self._make_serializable(query_results), f, indent=2, default=str)
            print(f"  {model_name} results saved to {model_path}")

        return eval_path

    def _make_serializable(self, obj):
        """Convert sets and other non-serializable types to serializable formats."""
        if isinstance(obj, set):
            return list(obj)
        elif isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(item) for item in obj]
        elif isinstance(obj, tuple):
            return list(obj)
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return obj


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Financial & Legal Enterprise Search Engine"
    )
    parser.add_argument('--docs', type=int, default=config.MAX_DOCS,
                        help='Number of documents to use')
    parser.add_argument('--skip-dense', action='store_true',
                        help='Skip dense retrieval (faster but less comprehensive)')
    parser.add_argument('--demo-only', action='store_true',
                        help='Run demo queries only (skip full evaluation)')
    parser.add_argument('--save-results', action='store_true',
                        help='Save results to output directory')
    args = parser.parse_args()

    print("=" * 60)
    print("Financial & Legal Enterprise Search Engine")
    print("Assignment 1 - Information Retrieval Course")
    print("=" * 60)

    # Load data
    print("\nLoading data...")
    from src.data_loader import MMDocIRDataLoader
    loader = MMDocIRDataLoader(max_docs=args.docs)
    
    # Try loading from MMDocRAG first, fall back to synthetic
    # Use 2000 examples for reasonable evaluation time
    documents, ground_truth = loader.load_from_mmdocrag(max_examples=2000)
    
    if documents is None or len(documents) < 10:
        print("MMDocRAG not available or too small. Using synthetic data...")
        documents = loader.generate_documents(args.docs)
        ground_truth = loader.create_ground_truth(documents)
    else:
        print(f"Loaded {len(documents)} documents from MMDocRAG")

    # Create search engine
    engine = SearchEngine(documents=documents, ground_truth=ground_truth)

    # Phase 1: Build indices
    engine.build_indices()
    engine.build_classical_retrieval()

    # Phase 2: Dense retrieval
    if not args.skip_dense:
        try:
            engine.build_dense_retrieval()
        except Exception as e:
            print(f"\nDense retrieval unavailable: {e}")
            print("Continuing with classical retrieval only...")

    # Phase 3: Re-ranking
    try:
        engine.build_reranker()
    except Exception as e:
        print(f"\nRe-ranking unavailable: {e}")

    # Phase 5: Multimodal
    try:
        engine.build_multimodal()
    except Exception as e:
        print(f"\nMultimodal retrieval unavailable: {e}")

    # Demo queries
    engine.run_demo_queries()
    engine.run_phrase_query_demo()

    # Phase 4: Evaluation
    if not args.demo_only:
        eval_results = engine.run_full_evaluation()

        if args.save_results:
            engine.save_results(eval_results)

    print("\n" + "=" * 60)
    print("Pipeline complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
