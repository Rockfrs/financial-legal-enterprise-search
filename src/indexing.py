"""
Phase 1: Indexing Module
Implements Inverted Index and Positional Index for efficient document retrieval.
"""
import json
import os
import pickle
import math
from collections import defaultdict, Counter

import config
from src.preprocessing import TextPreprocessor


class Document:
    """Represents a document with its metadata and content."""

    def __init__(self, doc_id: str, text: str, title: str = "",
                 doc_type: str = "text", source: str = "",
                 metadata: dict = None, image_path: str = None):
        self.doc_id = doc_id
        self.text = text
        self.title = title
        self.doc_type = doc_type  # "text", "table", "chart", "form"
        self.source = source
        self.metadata = metadata or {}
        self.image_path = image_path

    def __repr__(self):
        return f"Document(id={self.doc_id}, type={self.doc_type}, len={len(self.text)})"


class InvertedIndex:
    """
    Classic inverted index mapping terms to posting lists.
    Each posting contains (doc_id, term_frequency).
    """

    def __init__(self):
        self.index = defaultdict(list)  # term -> [(doc_id, tf), ...]
        self.doc_lengths = {}  # doc_id -> number of tokens
        self.doc_ids = set()
        self.term_df = defaultdict(int)  # term -> document frequency
        self.term_cf = defaultdict(int)  # term -> collection frequency
        self.total_docs = 0
        self.avg_doc_length = 0.0

    def add_document(self, doc_id: str, tokens: list):
        """Add a document to the inverted index."""
        self.doc_ids.add(doc_id)
        self.total_docs += 1
        self.doc_lengths[doc_id] = len(tokens)

        # Count term frequencies in this document
        tf_counter = Counter(tokens)

        for term, tf in tf_counter.items():
            # Check if doc_id already exists in posting list (shouldn't for new docs)
            self.index[term].append((doc_id, tf))
            self.term_df[term] += 1
            self.term_cf[term] += tf

        # Update average document length
        total_length = sum(self.doc_lengths.values())
        self.avg_doc_length = total_length / len(self.doc_ids) if self.doc_ids else 0.0

    def get_postings(self, term: str) -> list:
        """Get posting list for a term."""
        return self.index.get(term, [])

    def get_doc_freq(self, term: str) -> int:
        """Get document frequency for a term."""
        return self.term_df.get(term, 0)

    def get_term_freq_in_doc(self, term: str, doc_id: str) -> int:
        """Get term frequency in a specific document."""
        postings = self.get_postings(term)
        for pid, tf in postings:
            if pid == doc_id:
                return tf
        return 0

    def save(self, filepath: str):
        """Save the index to a file."""
        data = {
            'index': dict(self.index),
            'doc_lengths': self.doc_lengths,
            'term_df': dict(self.term_df),
            'term_cf': dict(self.term_cf),
            'total_docs': self.total_docs,
            'avg_doc_length': self.avg_doc_length,
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)

    def load(self, filepath: str):
        """Load the index from a file."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        self.index = defaultdict(list, data['index'])
        self.doc_lengths = data['doc_lengths']
        self.term_df = defaultdict(int, data['term_df'])
        self.term_cf = defaultdict(int, data['term_cf'])
        self.total_docs = data['total_docs']
        self.avg_doc_length = data['avg_doc_length']
        self.doc_ids = set(self.doc_lengths.keys())

    def vocabulary(self) -> set:
        """Return the vocabulary (all unique terms)."""
        return set(self.index.keys())


class PositionalIndex:
    """
    Positional inverted index mapping terms to posting lists with positions.
    Each posting contains (doc_id, [(position, tf), ...]).
    Enables phrase queries and proximity searches.
    """

    def __init__(self):
        self.index = defaultdict(list)  # term -> [(doc_id, [positions]), ...]
        self.doc_lengths = {}  # doc_id -> number of tokens
        self.doc_ids = set()
        self.term_df = defaultdict(int)
        self.total_docs = 0

    def add_document(self, doc_id: str, tokens: list):
        """Add a document to the positional index."""
        self.doc_ids.add(doc_id)
        self.total_docs += 1
        self.doc_lengths[doc_id] = len(tokens)

        # Build position lists for each term
        term_positions = defaultdict(list)
        for pos, token in enumerate(tokens):
            term_positions[token].append(pos)

        for term, positions in term_positions.items():
            self.index[term].append((doc_id, positions))
            self.term_df[term] += 1

    def get_postings(self, term: str) -> list:
        """Get posting list for a term with positions."""
        return self.index.get(term, [])

    def phrase_query(self, phrase_terms: list) -> set:
        """
        Find documents containing the exact phrase.

        Args:
            phrase_terms: List of terms forming the phrase

        Returns:
            Set of document IDs containing the phrase
        """
        if not phrase_terms:
            return set()

        if len(phrase_terms) == 1:
            return {pid for pid, _ in self.get_postings(phrase_terms[0])}

        # Get postings for first term
        first_postings = self.get_postings(phrase_terms[0])

        result = set()

        for doc_id, positions in first_postings:
            # For each candidate document, check if phrase exists
            all_positions = {}
            for term in phrase_terms:
                postings = self.get_postings(term)
                doc_pos_map = dict(postings)
                if doc_id not in doc_pos_map:
                    break
                all_positions[term] = set(doc_pos_map[doc_id])
            else:
                # Check if positions form a contiguous sequence
                for start_pos in all_positions[phrase_terms[0]]:
                    match = True
                    for i, term in enumerate(phrase_terms):
                        if (start_pos + i) not in all_positions[term]:
                            match = False
                            break
                    if match:
                        result.add(doc_id)
                        break

        return result

    def proximity_query(self, terms: list, max_distance: int) -> set:
        """
        Find documents where terms appear within a specified distance.
        """
        if not terms or len(terms) < 2:
            return set()

        first_postings = self.get_postings(terms[0])
        result = set()

        for doc_id, positions in first_postings:
            all_positions = {}
            for term in terms:
                postings = self.get_postings(term)
                doc_pos_map = dict(postings)
                if doc_id not in doc_pos_map:
                    break
                all_positions[term] = doc_pos_map[doc_id]
            else:
                # Check proximity
                p1 = all_positions[terms[0]]
                p2 = all_positions[terms[1]]
                for pos1 in p1:
                    for pos2 in p2:
                        if abs(pos1 - pos2) <= max_distance:
                            result.add(doc_id)
                            break
                    if doc_id in result:
                        break

        return result

    def save(self, filepath: str):
        """Save the positional index to a file."""
        data = {
            'index': dict(self.index),
            'doc_lengths': self.doc_lengths,
            'term_df': dict(self.term_df),
            'total_docs': self.total_docs,
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)

    def load(self, filepath: str):
        """Load the positional index from a file."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        self.index = defaultdict(list, data['index'])
        self.doc_lengths = data['doc_lengths']
        self.term_df = defaultdict(int, data['term_df'])
        self.total_docs = data['total_docs']
        self.doc_ids = set(self.doc_lengths.keys())


class IndexManager:
    """
    Manages the creation and maintenance of inverted and positional indices.
    """

    def __init__(self, preprocessor: TextPreprocessor = None):
        self.preprocessor = preprocessor or TextPreprocessor()
        self.inverted_index = InvertedIndex()
        self.positional_index = PositionalIndex()
        self.documents = {}  # doc_id -> Document

    def index_documents(self, documents: list):
        """
        Index a collection of documents.

        Args:
            documents: List of Document objects
        """
        print(f"Indexing {len(documents)} documents...")

        for doc in documents:
            self.documents[doc.doc_id] = doc
            tokens = self.preprocessor.preprocess(doc.text, for_indexing=True)
            self.inverted_index.add_document(doc.doc_id, tokens)
            self.positional_index.add_document(doc.doc_id, tokens)

        print(f"Indexing complete.")
        print(f"  Vocabulary size: {len(self.inverted_index.vocabulary())}")
        print(f"  Total documents: {self.inverted_index.total_docs}")
        print(f"  Avg doc length: {self.inverted_index.avg_doc_length:.2f}")

    def get_document(self, doc_id: str) -> Document:
        """Get a document by ID."""
        return self.documents.get(doc_id)

    def get_all_documents(self) -> list:
        """Return all indexed documents."""
        return list(self.documents.values())

    def save(self, directory: str = None):
        """Save all indices and document metadata."""
        if directory is None:
            directory = config.DATA_DIR

        os.makedirs(directory, exist_ok=True)

        self.inverted_index.save(os.path.join(directory, "inverted_index.pkl"))
        self.positional_index.save(os.path.join(directory, "positional_index.pkl"))

        # Save document metadata (without full text for large collections)
        doc_metadata = {
            doc_id: {
                'doc_id': doc.doc_id,
                'title': doc.title,
                'doc_type': doc.doc_type,
                'source': doc.source,
                'metadata': doc.metadata,
                'image_path': doc.image_path,
                'text_length': len(doc.text),
            }
            for doc_id, doc in self.documents.items()
        }

        with open(os.path.join(directory, "documents_metadata.json"), 'w') as f:
            json.dump(doc_metadata, f, indent=2, default=str)

        print(f"Indices saved to {directory}")

    def load(self, directory: str = None):
        """Load all indices and document metadata."""
        if directory is None:
            directory = config.DATA_DIR

        self.inverted_index.load(os.path.join(directory, "inverted_index.pkl"))
        self.positional_index.load(os.path.join(directory, "positional_index.pkl"))

        # Load document metadata
        with open(os.path.join(directory, "documents_metadata.json"), 'r') as f:
            doc_metadata = json.load(f)

        # Note: Full text is not loaded here; load separately if needed
        print(f"Indices loaded from {directory}")
        print(f"  Documents: {len(doc_metadata)}")

    def build_term_document_matrix(self) -> tuple:
        """
        Build a term-document matrix for TF-IDF computation.
        Returns matrix as a sparse representation.

        Returns:
            Tuple of (term_to_idx, doc_to_idx, matrix_data)
        """
        terms = sorted(self.inverted_index.vocabulary())
        term_to_idx = {term: i for i, term in enumerate(terms)}

        docs = sorted(self.inverted_index.doc_ids)
        doc_to_idx = {doc: i for i, doc in enumerate(docs)}

        # Build sparse matrix data
        rows, cols, values = [], [], []
        for term in terms:
            for doc_id, tf in self.inverted_index.get_postings(term):
                rows.append(term_to_idx[term])
                cols.append(doc_to_idx[doc_id])
                values.append(float(tf))

        return term_to_idx, doc_to_idx, (rows, cols, values, len(terms), len(docs))
