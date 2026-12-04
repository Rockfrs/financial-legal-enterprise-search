"""
Phase 3: Re-ranking Module
Implements a two-stage retrieval pipeline:
  Stage 1: Retrieve top-N candidates using BM25 or dense retrieval
  Stage 2: Re-rank using a cross-encoder model
"""
import os
import numpy as np

try:
    from sentence_transformers import CrossEncoder
    CROSS_ENCODER_AVAILABLE = True
except ImportError:
    CROSS_ENCODER_AVAILABLE = False
    print("WARNING: CrossEncoder not available. Using fallback re-ranker.")

import config
from src.indexing import IndexManager
from src.classical_retrieval import BM25Retriever
from src.dense_retrieval import DenseRetriever


class Reranker:
    """
    Cross-encoder based re-ranker for improving retrieval results.
    Cross-encoders jointly encode query-document pairs, providing
    more accurate relevance scores compared to bi-encoder approaches.
    """

    def __init__(self, model_name: str = config.CROSS_ENCODER_NAME):
        self.model_name = model_name
        self.model = None

        if CROSS_ENCODER_AVAILABLE:
            print(f"Loading cross-encoder model: {model_name}")
            try:
                self.model = CrossEncoder(model_name, max_length=512)
                print("Cross-encoder loaded successfully.")
            except Exception as e:
                print(f"Failed to load cross-encoder: {e}")
                print("Using fallback re-ranker (query overlap scoring).")
                self.model = None
        else:
            print("Cross-encoder not available. Using fallback re-ranker.")

    def rerank(self, query: str, candidates: list, k: int = 10) -> list:
        """
        Re-rank candidate documents using cross-encoder.

        Args:
            query: Search query
            candidates: List of (doc_id, bm25_score) tuples
            k: Number of results to return after re-ranking

        Returns:
            List of (doc_id, rerank_score) tuples, sorted by score
        """
        if not candidates:
            return []

        if self.model is not None:
            # Cross-encoder: encode query-document pairs
            pairs = []
            doc_ids = []
            for doc_id, _ in candidates:
                # We'll fill in text later
                doc_ids.append(doc_id)
                pairs.append([query, doc_id])  # Placeholder, will use actual text

            # Get document texts
            # This should be provided by the caller, but for now we use doc_id
            # In practice, we pass the actual document text
            return self._rerank_with_model(query, candidates, doc_ids, k)
        else:
            return self._rerank_fallback(query, candidates, k)

    def rerank_with_texts(self, query: str, candidates: list,
                          doc_texts: list, k: int = 10) -> list:
        """
        Re-rank using actual document texts.

        Args:
            query: Search query
            candidates: List of (doc_id, score) tuples
            doc_texts: List of document texts corresponding to candidates
            k: Number of results to return

        Returns:
            List of (doc_id, rerank_score) tuples
        """
        if not candidates:
            return []

        if self.model is not None:
            # Create query-document pairs
            pairs = [(query, text[:512]) for text in doc_texts]

            # Predict scores using cross-encoder
            scores = self.model.predict(pairs, show_progress_bar=False)

            # Combine with original scores
            results = []
            for i, (doc_id, orig_score) in enumerate(candidates):
                cross_score = float(scores[i])
                # Weighted combination: 70% cross-encoder, 30% original
                combined_score = 0.7 * cross_score + 0.3 * orig_score
                results.append((doc_id, combined_score))

            # Sort by combined score
            results.sort(key=lambda x: x[1], reverse=True)
            return results[:k]
        else:
            return self._rerank_fallback_with_texts(query, candidates, doc_texts, k)

    def _rerank_with_model(self, query: str, candidates: list,
                           doc_ids: list, k: int) -> list:
        """Internal method for model-based re-ranking."""
        # This method is kept for compatibility but rerank_with_texts
        # is the preferred method
        return candidates[:k]

    def _rerank_fallback(self, query: str, candidates: list, k: int) -> list:
        """Fallback re-ranking using term overlap."""
        query_terms = set(query.lower().split())
        results = []
        for doc_id, orig_score in candidates:
            # Simple overlap scoring (placeholder)
            # In practice, document text should be available
            score = orig_score  # Just keep original score
            results.append((doc_id, score))
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:k]

    def _rerank_fallback_with_texts(self, query: str, candidates: list,
                                    doc_texts: list, k: int) -> list:
        """
        Fallback re-ranking using query-term overlap and position.
        """
        query_terms = set(query.lower().split())

        results = []
        for i, (doc_id, orig_score) in enumerate(candidates):
            text = doc_texts[i].lower()
            doc_terms = set(text.split())

            # Overlap features
            overlap = len(query_terms & doc_terms)
            query_coverage = overlap / len(query_terms) if query_terms else 0

            # Early occurrence bonus (terms appearing earlier in document)
            first_positions = []
            for term in query_terms:
                pos = text.find(term)
                if pos >= 0:
                    first_positions.append(pos)

            position_bonus = 0
            if first_positions:
                avg_pos = sum(first_positions) / len(first_positions)
                # Normalize by document length
                position_bonus = 1.0 / (1.0 + avg_pos / max(len(text), 1))

            # Combined score
            combined_score = (
                0.4 * orig_score +
                0.4 * query_coverage +
                0.2 * position_bonus
            )
            results.append((doc_id, float(combined_score)))

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:k]


class TwoStageRetrievalPipeline:
    """
    Two-stage retrieval pipeline:
      Stage 1: Retrieve top-K candidates using BM25 or dense retrieval
      Stage 2: Re-rank candidates using cross-encoder
    """

    def __init__(self, index_manager: IndexManager):
        self.index_manager = index_manager
        self.bm25_retriever = BM25Retriever(index_manager)
        self.reranker = Reranker()

        # Also set up dense retriever if available
        try:
            self.dense_retriever = DenseRetriever(index_manager)
            self.has_dense = True
        except Exception:
            self.has_dense = False
            self.dense_retriever = None

    def retrieve(self, query: str,
                 stage1_model: str = 'bm25',
                 stage1_k: int = config.TOP_K_RERANK_STAGE1,
                 stage2_k: int = config.TOP_K_RERANK_FINAL,
                 k: int = None) -> dict:
        """
        Execute two-stage retrieval.

        Args:
            query: Search query
            stage1_model: 'bm25' or 'dense'
            stage1_k: Number of candidates to retrieve in stage 1
            stage2_k: Number of final results after re-ranking
            k: If provided, overrides stage2_k (number of final results)

        Returns:
            Dictionary with 'before_rerank' and 'after_rerank' results
        """
        if k is not None:
            stage2_k = k

        # Stage 1: Retrieve candidates
        if stage1_model == 'bm25':
            candidates = self.bm25_retriever.retrieve(query, k=stage1_k)
        elif stage1_model == 'dense' and self.has_dense:
            if self.dense_retriever.doc_embeddings is None:
                self.dense_retriever.encode_documents()
            candidates = self.dense_retriever.retrieve(query, k=stage1_k,
                                                        similarity='cosine')
        else:
            raise ValueError(f"Unknown stage1 model: {stage1_model}")

        # Get document texts for re-ranking
        doc_texts = []
        for doc_id, _ in candidates:
            doc = self.index_manager.get_document(doc_id)
            if doc:
                doc_texts.append(doc.text or doc.title)
            else:
                doc_texts.append("")

        # Stage 2: Re-rank
        reranked = self.reranker.rerank_with_texts(
            query, candidates, doc_texts, k=stage2_k
        )

        return {
            'before_rerank': candidates[:stage2_k],
            'after_rerank': reranked,
            'all_candidates': candidates,
        }

    def compare_reranking(self, query: str,
                          stage1_k: int = 50,
                          stage2_k: int = 10) -> dict:
        """
        Compare results before and after re-ranking for analysis.
        """
        # Get BM25 results (before reranking)
        bm25_results = self.bm25_retriever.retrieve(query, k=stage1_k)

        doc_texts = []
        for doc_id, _ in bm25_results:
            doc = self.index_manager.get_document(doc_id)
            doc_texts.append(doc.text or doc.title if doc else "")

        # Re-rank
        reranked = self.reranker.rerank_with_texts(
            query, bm25_results, doc_texts, k=stage2_k
        )

        # Analyze differences
        bm25_ids = [doc_id for doc_id, _ in bm25_results[:stage2_k]]
        rerank_ids = [doc_id for doc_id, _ in reranked]

        position_changes = {}
        for i, doc_id in enumerate(rerank_ids):
            if doc_id in bm25_ids:
                old_pos = bm25_ids.index(doc_id)
                position_changes[doc_id] = {
                    'old_position': old_pos,
                    'new_position': i,
                    'improved': i < old_pos,
                }

        # New docs that appeared in reranked but not in BM25 top-k
        new_docs = set(rerank_ids) - set(bm25_ids)

        return {
            'bm25_results': bm25_results[:stage2_k],
            'reranked_results': reranked,
            'position_changes': position_changes,
            'new_docs_in_rerank': list(new_docs),
            'rank_improved_count': sum(1 for v in position_changes.values() if v['improved']),
            'rank_dropped_count': sum(1 for v in position_changes.values() if not v['improved']),
        }


if __name__ == "__main__":
    print("Re-ranking Module loaded.")
    print("Models: Cross-encoder re-ranking with two-stage pipeline")
