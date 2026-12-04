"""
Phase 1: Classical Retrieval Models
Implements Boolean retrieval, TF-IDF vector retrieval, and BM25 ranking.
"""
import math
import heapq
from collections import defaultdict

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize as sparse_normalize

import config
from src.indexing import IndexManager, InvertedIndex, PositionalIndex
from src.preprocessing import TextPreprocessor


class BooleanRetriever:
    """
    Boolean retrieval model using the inverted index.
    Supports AND, OR, NOT operations and phrase queries.
    """

    def __init__(self, index_manager: IndexManager):
        self.index_manager = index_manager
        self.inverted_index = index_manager.inverted_index
        self.positional_index = index_manager.positional_index
        self.preprocessor = index_manager.preprocessor

    def _term_docs(self, term: str) -> set:
        """Get set of document IDs containing a term."""
        postings = self.inverted_index.get_postings(term)
        return {doc_id for doc_id, _ in postings}

    def _not_term_docs(self, term: str) -> set:
        """Get set of document IDs NOT containing a term."""
        all_docs = self.inverted_index.doc_ids
        term_docs = self._term_docs(term)
        return all_docs - term_docs

    def retrieve(self, query: str) -> list:
        """
        Parse and execute a Boolean query.
        Supports operators: AND, OR, NOT, and phrase queries (quoted strings).

        Args:
            query: Boolean query string

        Returns:
            List of matching document IDs
        """
        # Check for phrase query
        if '"' in query:
            return self._phrase_query(query)

        # Parse the query
        tokens = query.upper().split()
        terms = []
        operators = []

        for token in tokens:
            if token in ('AND', 'OR', 'NOT'):
                operators.append(token)
            else:
                terms.append(token)

        if not terms:
            return []

        # Default to AND if no operators
        if not operators:
            operators = ['AND'] * (len(terms) - 1)

        # Process terms
        result = None
        current_op = 'AND'

        for i, term in enumerate(terms):
            term_lower = term.lower()

            if i > 0:
                # Apply previous operator
                prev_term = terms[i - 1].lower()

            if result is None:
                result = self._term_docs(term_lower)
            else:
                if current_op == 'AND':
                    result = result & self._term_docs(term_lower)
                elif current_op == 'OR':
                    result = result | self._term_docs(term_lower)
                elif current_op == 'NOT':
                    result = result & self._not_term_docs(term_lower)

            if i < len(operators):
                current_op = operators[i]

        # Handle NOT at the beginning
        if operators and operators[0] == 'NOT':
            first_term = terms[0].lower()
            result = self._not_term_docs(first_term)
            # Continue with remaining terms
            for i, term in enumerate(terms[1:], 1):
                if i - 1 < len(operators):
                    op = operators[i - 1]
                else:
                    op = 'AND'
                if op == 'AND':
                    result = result & self._term_docs(term.lower())
                elif op == 'OR':
                    result = result | self._term_docs(term.lower())

        return list(result) if result else []

    def _phrase_query(self, query: str) -> list:
        """Handle phrase queries using positional index."""
        # Extract phrases from query
        phrases = []
        # Simple phrase extraction: find quoted text
        import re
        matches = re.findall(r'"([^"]+)"', query)

        for phrase in matches:
            tokens = self.preprocessor.preprocess(phrase, for_indexing=True)
            if tokens:
                doc_ids = self.positional_index.phrase_query(tokens)
                phrases.append(doc_ids)

        # Intersect all phrase results
        if not phrases:
            return []
        result = phrases[0]
        for p in phrases[1:]:
            result = result & p

        return list(result)

    def retrieve_simple(self, query_terms: list, operation: str = 'AND') -> list:
        """
        Simple boolean retrieval with a list of terms.
        """
        if not query_terms:
            return []

        result = None
        for term in query_terms:
            term_docs = self._term_docs(term)
            if result is None:
                result = term_docs.copy()
            else:
                if operation == 'AND':
                    result &= term_docs
                elif operation == 'OR':
                    result |= term_docs

        return list(result) if result else []


class TFIDFRetriever:
    """
    TF-IDF vector space retrieval model.
    Computes TF-IDF vectors for documents and queries, then retrieves
    using cosine similarity.
    """

    def __init__(self, index_manager: IndexManager):
        self.index_manager = index_manager
        self.inverted_index = index_manager.inverted_index
        self.documents = index_manager.documents
        self.preprocessor = index_manager.preprocessor
        self.vocab = None
        self.term_to_idx = {}
        self.doc_to_idx = {}
        self.tfidf_matrix = None
        self.idf_vector = None
        self._build_tfidf_matrix()

    def _build_tfidf_matrix(self):
        """Build the TF-IDF matrix for all documents."""
        print("Building TF-IDF matrix...")

        # Get vocabulary
        self.vocab = sorted(self.inverted_index.vocabulary())
        self.term_to_idx = {term: i for i, term in enumerate(self.vocab)}

        docs = sorted(self.inverted_index.doc_ids)
        self.doc_to_idx = {doc: i for i, doc in enumerate(docs)}

        N = self.inverted_index.total_docs

        # Build sparse matrix
        rows, cols, values = [], [], []

        for term in self.vocab:
            postings = self.inverted_index.get_postings(term)
            df = len(postings)
            if df == 0:
                continue
            idf = math.log((N - df + 0.5) / (df + 0.5) + 1)  # BM25-style IDF smoothing
            term_idx = self.term_to_idx[term]

            for doc_id, tf in postings:
                # TF normalization: log(1 + tf)
                tf_norm = 1 + math.log(tf) if tf > 0 else 0
                rows.append(term_idx)
                cols.append(self.doc_to_idx[doc_id])
                values.append(tf_norm * idf)

        # Create sparse matrix (terms x documents)
        self.tfidf_matrix = csr_matrix(
            (values, (rows, cols)),
            shape=(len(self.vocab), len(docs))
        )

        # Normalize document vectors to unit length (for cosine similarity)
        self.tfidf_matrix = sparse_normalize(self.tfidf_matrix, norm='l2', axis=0)

        # Store IDF values
        self.idf_vector = {}
        for term in self.vocab:
            df = self.inverted_index.get_doc_freq(term)
            self.idf_vector[term] = math.log((N - df + 0.5) / (df + 0.5) + 1) if df > 0 else 0.0

        print(f"TF-IDF matrix shape: {self.tfidf_matrix.shape}")
        print(f"Vocabulary size: {len(self.vocab)}")

    def _get_query_vector(self, query_terms: list) -> np.ndarray:
        """Convert query terms to TF-IDF vector."""
        query_vec = np.zeros(len(self.vocab))

        for term in query_terms:
            if term in self.term_to_idx:
                idx = self.term_to_idx[term]
                query_vec[idx] += 1.0

        # Apply IDF weighting
        for i, term in enumerate(self.vocab):
            query_vec[i] *= self.idf_vector.get(term, 0.0)

        # Normalize
        norm = np.linalg.norm(query_vec)
        if norm > 0:
            query_vec = query_vec / norm

        return query_vec

    def retrieve(self, query: str, k: int = 10) -> list:
        """
        Retrieve top-k documents using TF-IDF cosine similarity.

        Returns:
            List of (doc_id, score) tuples, sorted by score
        """
        query_terms = self.preprocessor.preprocess(query, for_indexing=True)
        if not query_terms:
            return []

        query_vec = self._get_query_vector(query_terms)

        # Cosine similarity = dot product of normalized vectors
        scores = query_vec @ self.tfidf_matrix  # (1 x vocab) @ (vocab x docs) = (1 x docs)
        scores = np.array(scores).flatten()

        # Get top-k
        top_indices = np.argsort(scores)[::-1][:k]
        results = []
        for idx in top_indices:
            score = scores[idx]
            if score > 0:
                doc_id = list(self.doc_to_idx.keys())[idx]
                results.append((doc_id, float(score)))

        return results


class BM25Retriever:
    """
    BM25 ranking model implementation.
    Uses the BM25 formula for document ranking.

    BM25(d, Q) = sum over terms q in Q of:
        IDF(q) * (tf(q, d) * (k1 + 1)) / (tf(q, d) + k1 * (1 - b + b * |d| / avgdl))
    """

    def __init__(self, index_manager: IndexManager,
                 k1: float = config.BM25_K1,
                 b: float = config.BM25_B):
        self.index_manager = index_manager
        self.inverted_index = index_manager.inverted_index
        self.documents = index_manager.documents
        self.preprocessor = index_manager.preprocessor
        self.k1 = k1
        self.b = b

        # Precompute IDF values
        self.idf_cache = {}
        self._precompute_idf()

    def _precompute_idf(self):
        """Precompute IDF values for all terms."""
        N = self.inverted_index.total_docs
        for term in self.inverted_index.vocabulary():
            df = self.inverted_index.get_doc_freq(term)
            # BM25 IDF with smoothing
            self.idf_cache[term] = math.log((N - df + 0.5) / (df + 0.5) + 1)

    def compute_bm25_score(self, query_terms: list, doc_id: str) -> float:
        """Compute BM25 score for a document given query terms."""
        score = 0.0
        doc_length = self.inverted_index.doc_lengths.get(doc_id, 1)
        avgdl = self.inverted_index.avg_doc_length

        for term in query_terms:
            tf = self.inverted_index.get_term_freq_in_doc(term, doc_id)
            if tf == 0:
                continue

            idf = self.idf_cache.get(term, 0.0)
            # BM25 formula
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * doc_length / (avgdl if avgdl > 0 else 1))
            score += idf * (numerator / denominator)

        return score

    def retrieve(self, query: str, k: int = 10) -> list:
        """
        Retrieve top-k documents using BM25.

        Returns:
            List of (doc_id, score) tuples, sorted by score
        """
        query_terms = self.preprocessor.preprocess(query, for_indexing=True)
        if not query_terms:
            return []

        # Collect candidate documents (documents containing at least one query term)
        candidate_docs = set()
        for term in query_terms:
            postings = self.inverted_index.get_postings(term)
            for doc_id, _ in postings:
                candidate_docs.add(doc_id)

        if not candidate_docs:
            return []

        # Compute BM25 scores
        scores = []
        for doc_id in candidate_docs:
            score = self.compute_bm25_score(query_terms, doc_id)
            if score > 0:
                scores.append((doc_id, score))

        # Sort by score descending and take top-k
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:k]

    def retrieve_all_scores(self, query: str) -> list:
        """Retrieve all documents with their BM25 scores."""
        query_terms = self.preprocessor.preprocess(query, for_indexing=True)
        if not query_terms:
            return []

        candidate_docs = set()
        for term in query_terms:
            postings = self.inverted_index.get_postings(term)
            for doc_id, _ in postings:
                candidate_docs.add(doc_id)

        scores = []
        for doc_id in candidate_docs:
            score = self.compute_bm25_score(query_terms, doc_id)
            if score > 0:
                scores.append((doc_id, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores


# =============================================================================
# Comparison and Ranking
# =============================================================================

class RetrievalPipeline:
    """
    Combines multiple classical retrieval models and provides comparison.
    """

    def __init__(self, index_manager: IndexManager):
        self.index_manager = index_manager
        self.boolean_retriever = BooleanRetriever(index_manager)
        self.tfidf_retriever = TFIDFRetriever(index_manager)
        self.bm25_retriever = BM25Retriever(index_manager)

    def search(self, query: str, model: str = 'bm25', k: int = 10) -> list:
        """Search using specified model."""
        if model == 'boolean':
            results = self.boolean_retriever.retrieve(query)
            return [(doc_id, 1.0) for doc_id in results]
        elif model == 'tfidf':
            return self.tfidf_retriever.retrieve(query, k)
        elif model == 'bm25':
            return self.bm25_retriever.retrieve(query, k)
        else:
            raise ValueError(f"Unknown model: {model}")

    def compare_models(self, query: str, k: int = 10) -> dict:
        """Compare all classical retrieval models for a query."""
        results = {}
        results['boolean'] = self.boolean_retriever.retrieve(query)
        results['tfidf'] = self.tfidf_retriever.retrieve(query, k)
        results['bm25'] = self.bm25_retriever.retrieve(query, k)
        return results


if __name__ == "__main__":
    # Quick test
    print("Classical Retrieval Module loaded successfully.")
    print("Models available: Boolean, TF-IDF, BM25")
