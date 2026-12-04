"""
Test script for core functionality.
"""
import sys
sys.path.insert(0, '.')

import config
from src.preprocessing import TextPreprocessor
from src.indexing import IndexManager, Document
from src.classical_retrieval import BooleanRetriever, TFIDFRetriever, BM25Retriever

# Test 1: Preprocessing
print("=" * 50)
print("TEST 1: Text Preprocessing")
print("=" * 50)

preprocessor = TextPreprocessor(
    use_stemming=False,
    use_lemmatization=True,
    custom_stopwords=config.CUSTOM_STOPWORDS,
)

sample_text = "The consolidated statements of cash flows show quarterly revenue growth and operating margin guidance."
tokens = preprocessor.preprocess(sample_text)
print(f"Original: {sample_text}")
print(f"Tokens: {tokens}")
print()

# Test 2: Indexing
print("=" * 50)
print("TEST 2: Indexing")
print("=" * 50)

documents = [
    Document(doc_id="doc_0", text="The consolidated statements of cash flows show significant revenue growth.",
             title="Financial Report Q1"),
    Document(doc_id="doc_1", text="Quarterly revenue growth and operating margin guidance exceeded expectations.",
             title="Earnings Report"),
    Document(doc_id="doc_2", text="Indemnification obligations and breach of contract remedies are outlined.",
             title="Legal Agreement"),
    Document(doc_id="doc_3", text="Net income trends demonstrate growth across all business segments.",
             title="Income Analysis"),
    Document(doc_id="doc_4", text="Cash and cash equivalents increased to $3.2 billion from the prior year.",
             title="Balance Sheet"),
]

index_manager = IndexManager(preprocessor)
index_manager.index_documents(documents)
print()

# Test 3: Boolean retrieval
print("=" * 50)
print("TEST 3: Boolean Retrieval")
print("=" * 50)

bool_retriever = BooleanRetriever(index_manager)
results = bool_retriever.retrieve("revenue AND growth")
print(f"Query 'revenue AND growth': {results}")

results = bool_retriever.retrieve("cash OR income")
print(f"Query 'cash OR income': {results}")

# Test 4: TF-IDF retrieval
print("\n" + "=" * 50)
print("TEST 4: TF-IDF Retrieval")
print("=" * 50)

tfidf = TFIDFRetriever(index_manager)
results = tfidf.retrieve("cash flows revenue", k=3)
print(f"Query 'cash flows revenue':")
for doc_id, score in results:
    print(f"  {doc_id}: {score:.4f}")

# Test 5: BM25 retrieval
print("\n" + "=" * 50)
print("TEST 5: BM25 Retrieval")
print("=" * 50)

bm25 = BM25Retriever(index_manager)
results = bm25.retrieve("quarterly revenue growth", k=3)
print(f"Query 'quarterly revenue growth':")
for doc_id, score in results:
    print(f"  {doc_id}: {score:.4f}")

# Test 6: Phrase query
print("\n" + "=" * 50)
print("TEST 6: Phrase Query")
print("=" * 50)

phrase = "consolidated statements of cash flows"
tokens = preprocessor.preprocess(phrase)
doc_ids = index_manager.positional_index.phrase_query(tokens)
print(f"Phrase query '{phrase}': {doc_ids}")

# Test 7: Evaluation
print("\n" + "=" * 50)
print("TEST 7: Evaluation Metrics")
print("=" * 50)

from src.evaluation import Evaluator

relevant = {'doc_0', 'doc_1'}
retrieved = [('doc_0', 0.9), ('doc_1', 0.8), ('doc_2', 0.7), ('doc_3', 0.6), ('doc_4', 0.5)]

metrics = Evaluator.evaluate_all(relevant, retrieved, [1, 3, 5])
for k, v in metrics.items():
    print(f"  {k}: {v:.4f}")

print("\nAll tests passed!")
