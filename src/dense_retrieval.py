"""
Phase 2: Dense Retrieval Models
Implements DPR/Sentence-BERT dense retrieval, ColBERT-style late interaction,
and cosine/dot-product similarity search.
"""
import os
import pickle
import math
import numpy as np
from collections import defaultdict

try:
    from sentence_transformers import SentenceTransformer, CrossEncoder
    from sentence_transformers.util import semantic_search, cos_sim
    DENSE_AVAILABLE = True
except ImportError:
    DENSE_AVAILABLE = False
    print("WARNING: sentence-transformers not available. Dense retrieval will use fallback.")

import config
from src.indexing import IndexManager
from src.preprocessing import TextPreprocessor


class DenseRetriever:
    """
    Dense retrieval using Sentence-BERT embeddings.
    Encodes documents and queries into dense vectors and retrieves
    using cosine similarity or dot product.
    """

    def __init__(self, index_manager: IndexManager,
                 model_name: str = config.DENSE_MODEL_NAME):
        self.index_manager = index_manager
        self.model_name = model_name
        self.preprocessor = index_manager.preprocessor
        self.documents = index_manager.documents
        self.doc_ids = sorted(self.documents.keys())
        self.doc_embeddings = None
        self.query_embeddings = None
        self.embedding_dim = None

        if DENSE_AVAILABLE:
            self._load_model()
        else:
            # Fallback: use TF-IDF + random projection for demonstration
            self._setup_fallback()

    def _load_model(self):
        """Load the Sentence-BERT model."""
        print(f"Loading dense retrieval model: {self.model_name}")
        try:
            self.model = SentenceTransformer(self.model_name)
            self.embedding_dim = self.model.get_sentence_embedding_dimension()
            print(f"Model loaded. Embedding dimension: {self.embedding_dim}")
        except Exception as e:
            print(f"Failed to load model {self.model_name}: {e}")
            print("Falling back to random projection method.")
            self._setup_fallback()

    def _setup_fallback(self):
        """Set up fallback using TF-IDF with random projection."""
        print("Setting up fallback dense retrieval using random projection...")
        self.model = None
        self.embedding_dim = 128  # Random projection dimension

        # Build TF-IDF vectors for projection
        from src.classical_retrieval import TFIDFRetriever
        self.tfidf_retriever = TFIDFRetriever(self.index_manager)

        # Random projection matrix
        np.random.seed(config.RANDOM_SEED)
        vocab_size = len(self.tfidf_retriever.vocab)
        self.projection_matrix = np.random.randn(vocab_size, self.embedding_dim) * 0.01

    def encode_documents(self, batch_size: int = 32):
        """
        Encode all documents into dense embeddings.
        """
        print(f"Encoding {len(self.doc_ids)} documents...")

        if DENSE_AVAILABLE and self.model is not None:
            # Get text content for all documents
            doc_texts = []
            for doc_id in self.doc_ids:
                doc = self.documents[doc_id]
                text = doc.text if doc.text else doc.title
                doc_texts.append(text[:500])  # Truncate for efficiency

            # Batch encoding
            self.doc_embeddings = self.model.encode(
                doc_texts,
                batch_size=batch_size,
                show_progress_bar=True,
                convert_to_numpy=True,
                normalize_embeddings=True  # For cosine similarity
            )
        else:
            # Fallback: TF-IDF + random projection
            if hasattr(self, 'tfidf_retriever'):
                # Get TF-IDF vectors and project
                self.doc_embeddings = self.tfidf_retriever.tfidf_matrix.T.toarray() @ self.projection_matrix
                # Normalize
                norms = np.linalg.norm(self.doc_embeddings, axis=1, keepdims=True)
                norms[norms == 0] = 1
                self.doc_embeddings = self.doc_embeddings / norms

        self.embedding_dim = self.doc_embeddings.shape[1]
        print(f"Document embeddings shape: {self.doc_embeddings.shape}")

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a query into a dense embedding."""
        if DENSE_AVAILABLE and self.model is not None:
            embedding = self.model.encode(
                query,
                convert_to_numpy=True,
                normalize_embeddings=True
            )
        else:
            # Fallback: TF-IDF + projection
            query_terms = self.preprocessor.preprocess(query, for_indexing=True)
            query_vec = self.tfidf_retriever._get_query_vector(query_terms)
            embedding = query_vec @ self.projection_matrix
            # Normalize
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm

        return embedding

    def retrieve(self, query: str, k: int = 10,
                 similarity: str = 'cosine') -> list:
        """
        Retrieve top-k documents using dense retrieval.

        Args:
            query: Search query
            k: Number of results to return
            similarity: 'cosine' or 'dot_product'

        Returns:
            List of (doc_id, score) tuples
        """
        if self.doc_embeddings is None:
            self.encode_documents()

        query_emb = self.encode_query(query)

        if similarity == 'cosine':
            # Cosine similarity = dot product of normalized vectors
            scores = self.doc_embeddings @ query_emb
        elif similarity == 'dot_product':
            # Dot product (not normalized)
            scores = np.dot(self.doc_embeddings, query_emb)
        else:
            raise ValueError(f"Unknown similarity: {similarity}")

        # Get top-k
        top_indices = np.argsort(scores)[::-1][:k]
        results = []
        for idx in top_indices:
            score = scores[idx]
            if score > 0:
                doc_id = self.doc_ids[idx]
                results.append((doc_id, float(score)))

        return results

    def batch_retrieve(self, queries: list, k: int = 10) -> dict:
        """Batch retrieval for multiple queries."""
        results = {}
        for query in queries:
            results[query] = self.retrieve(query, k)
        return results

    def save(self, filepath: str = None):
        """Save document embeddings."""
        if filepath is None:
            filepath = os.path.join(config.DATA_DIR, "doc_embeddings.pkl")

        data = {
            'doc_ids': self.doc_ids,
            'embeddings': self.doc_embeddings,
            'model_name': self.model_name,
            'embedding_dim': self.embedding_dim,
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        print(f"Embeddings saved to {filepath}")

    def load(self, filepath: str = None):
        """Load document embeddings."""
        if filepath is None:
            filepath = os.path.join(config.DATA_DIR, "doc_embeddings.pkl")

        with open(filepath, 'rb') as f:
            data = pickle.load(f)

        self.doc_ids = data['doc_ids']
        self.doc_embeddings = data['embeddings']
        self.embedding_dim = data['embedding_dim']
        print(f"Embeddings loaded from {filepath}: {self.doc_embeddings.shape}")


class ColBERTRetriever:
    """
    ColBERT-style late interaction retrieval.
    Instead of a single embedding per document, ColBERT uses
    token-level embeddings and performs MaxSim (maximum similarity).

    This implementation uses a simplified version with Sentence-BERT
    that produces embeddings at the word/token level.
    """

    def __init__(self, index_manager: IndexManager,
                 model_name: str = config.SENTENCE_BERT_MODEL):
        self.index_manager = index_manager
        self.model_name = model_name
        self.documents = index_manager.documents
        self.doc_ids = sorted(self.documents.keys())
        self.doc_token_embeddings = {}  # doc_id -> token embeddings
        self.query_token_embeddings = {}  # cache for queries
        self.max_tokens = 512

        if DENSE_AVAILABLE:
            print(f"Loading ColBERT-style model: {model_name}")
            try:
                self.model = SentenceTransformer(model_name)
            except Exception as e:
                print(f"Failed to load ColBERT model: {e}")
                self.model = None
        else:
            self.model = None

    def encode_document_tokens(self, doc_id: str) -> np.ndarray:
        """
        Encode document into token-level embeddings.
        Returns a matrix of shape (num_tokens, embedding_dim).
        """
        if doc_id in self.doc_token_embeddings:
            return self.doc_token_embeddings[doc_id]

        doc = self.documents[doc_id]
        text = doc.text if doc.text else doc.title

        # Truncate text
        text = text[:2000]  # Limit length

        if self.model is not None:
            # Use Sentence-BERT to get token embeddings
            # We split into chunks of tokens
            tokens = self.model.tokenize([text])
            input_ids = tokens['input_ids'][0]

            # Get embeddings for each token
            embeddings = self.model.encode([text],
                                           output_value='token_embeddings',
                                           convert_to_numpy=True,
                                           normalize_embeddings=True)

            token_embeddings = embeddings[0]  # Remove batch dimension
            # Filter out padding tokens
            token_embeddings = token_embeddings[:len(input_ids)]

        else:
            # Fallback: simple word-level embeddings
            words = text.split()[:200]
            # Use hash-based embeddings
            dim = 128
            token_embeddings = np.zeros((len(words), dim))
            for i, word in enumerate(words):
                # Simple hash-based embedding
                hash_val = hash(word) % (10**8)
                np.random.seed(hash_val)
                token_embeddings[i] = np.random.randn(dim)
            # Normalize
            norms = np.linalg.norm(token_embeddings, axis=1, keepdims=True)
            norms[norms == 0] = 1
            token_embeddings = token_embeddings / norms

        self.doc_token_embeddings[doc_id] = token_embeddings
        return token_embeddings

    def encode_query_tokens(self, query: str) -> np.ndarray:
        """Encode query into token-level embeddings."""
        if self.model is not None:
            tokens = self.model.tokenize([query])
            input_ids = tokens['input_ids'][0]
            embeddings = self.model.encode([query],
                                           output_value='token_embeddings',
                                           convert_to_numpy=True,
                                           normalize_embeddings=True)
            return embeddings[0][:len(input_ids)]
        else:
            # Fallback
            words = query.split()[:50]
            dim = 128
            token_embeddings = np.zeros((len(words), dim))
            for i, word in enumerate(words):
                hash_val = hash(word) % (10**8)
                np.random.seed(hash_val)
                token_embeddings[i] = np.random.randn(dim)
            norms = np.linalg.norm(token_embeddings, axis=1, keepdims=True)
            norms[norms == 0] = 1
            return token_embeddings / norms

    def maxsim_score(self, query_embeddings: np.ndarray,
                     doc_embeddings: np.ndarray) -> float:
        """
        Compute MaxSim score (ColBERT late interaction).
        For each query token, find the maximum similarity to any document token.
        Score = sum of max similarities (scaled by query length).
        """
        # Compute similarity matrix: (query_tokens x doc_tokens)
        sim_matrix = np.dot(query_embeddings, doc_embeddings.T)

        # For each query token, find max similarity across doc tokens
        max_sims = np.max(sim_matrix, axis=1)

        # Sum of max similarities (ColBERT scoring)
        score = np.sum(max_sims)

        # Scale by 1/ sqrt(query_length) for stability
        score = score / math.sqrt(len(query_embeddings))

        return float(score)

    def retrieve(self, query: str, k: int = 10) -> list:
        """Retrieve top-k documents using ColBERT-style MaxSim."""
        # Encode query
        query_embs = self.encode_query_tokens(query)

        # Score all documents
        scores = []
        for doc_id in self.doc_ids:
            doc_embs = self.encode_document_tokens(doc_id)
            score = self.maxsim_score(query_embs, doc_embs)
            if score > 0:
                scores.append((doc_id, score))

        # Sort and take top-k
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:k]

    def retrieve_dot_product(self, query: str, k: int = 10) -> list:
        """Retrieve using dot product (alternative to cosine)."""
        # Similar to retrieve but using raw dot product
        query_embs = self.encode_query_tokens(query)

        scores = []
        for doc_id in self.doc_ids:
            doc_embs = self.encode_document_tokens(doc_id)
            # Dot product based MaxSim
            sim_matrix = np.dot(query_embs, doc_embs.T)
            max_sims = np.max(sim_matrix, axis=1)
            score = float(np.sum(max_sims))
            if score > 0:
                scores.append((doc_id, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:k]


class DenseRetrievalComparison:
    """
    Compare different dense retrieval strategies.
    """

    def __init__(self, index_manager: IndexManager):
        self.index_manager = index_manager
        self.dense_retriever = DenseRetriever(index_manager)
        self.colbert_retriever = ColBERTRetriever(index_manager)

    def encode_all(self):
        """Pre-compute all embeddings."""
        self.dense_retriever.encode_documents()
        # Pre-compute ColBERT token embeddings
        print("Pre-computing ColBERT token embeddings...")
        for doc_id in self.colbert_retriever.doc_ids:
            self.colbert_retriever.encode_document_tokens(doc_id)
        print("Done.")

    def compare(self, query: str, k: int = 10) -> dict:
        """Compare all dense retrieval methods."""
        results = {}

        # Dense retrieval with cosine similarity
        results['dense_cosine'] = self.dense_retriever.retrieve(
            query, k, similarity='cosine'
        )

        # Dense retrieval with dot product
        results['dense_dot'] = self.dense_retriever.retrieve(
            query, k, similarity='dot_product'
        )

        # ColBERT-style retrieval
        results['colbert'] = self.colbert_retriever.retrieve(query, k)

        # ColBERT with dot product
        results['colbert_dot'] = self.colbert_retriever.retrieve_dot_product(query, k)

        return results


if __name__ == "__main__":
    print("Dense Retrieval Module loaded.")
    print("Models: Sentence-BERT dense, ColBERT-style late interaction")
