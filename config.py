"""
Configuration file for the Financial & Legal Enterprise Search Engine.
"""
import os

# =============================================================================
# Paths
# =============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
MODELS_DIR = os.path.join(BASE_DIR, "models")
LOGS_DIR = os.path.join(BASE_DIR, "logs")

for d in [DATA_DIR, OUTPUT_DIR, MODELS_DIR, LOGS_DIR]:
    os.makedirs(d, exist_ok=True)

# =============================================================================
# Dataset
# =============================================================================
DATASET_NAME = "MMDocIR/MMDocIR_Train_Dataset"
MAX_DOCS = 500  # Limit number of documents for demonstration
MAX_IMAGE_SIZE = 224  # For image preprocessing
IMAGE_SAMPLE_RATIO = 0.3  # Take 30% of documents with images for multimodal demo

# =============================================================================
# Preprocessing
# =============================================================================
CUSTOM_STOPWORDS = {
    # Legal stopwords
    "hereby", "hereto", "hereof", "thereof", "wherein", "whereby",
    "such", "shall", "may", "must", "will", "would", "could", "should",
    "said", "article", "section", "subsection", "clause", "paragraph",
    # Financial stopwords
    "fiscal", "quarter", "annual", "consolidated", "statements",
    "following", "including", "excluding", "according",
}

# =============================================================================
# Model Names
# =============================================================================
# Dense retrieval models
DENSE_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
# Financial domain-specific (fallback if DENSE_MODEL_NAME unavailable)
FINANCIAL_MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
# Cross-encoder for re-ranking
CROSS_ENCODER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
# Sentence-BERT for sentence embeddings in ColBERT
SENTENCE_BERT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# CLIP model for multimodal retrieval
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"

# =============================================================================
# Retrieval Parameters
# =============================================================================
TOP_K_CLASSICAL = 10
TOP_K_DENSE = 10
TOP_K_RERANK_STAGE1 = 50
TOP_K_RERANK_FINAL = 10

# BM25 parameters
BM25_K1 = 1.2
BM25_B = 0.75

# =============================================================================
# Example Queries (Financial & Legal)
# =============================================================================
EXAMPLE_QUERIES = {
    "financial": [
        "quarterly revenue growth and operating margin guidance",
        "year-over-year net income trends with supporting financial chart evidence",
        "consolidated statements of cash flows",
        "earnings per share and dividend payments",
        "debt to equity ratio and liquidity position",
    ],
    "legal": [
        "indemnification obligations and breach of contract remedies",
        "force majeure provisions in supply chain agreements",
        "confidentiality and non-disclosure clauses",
        "termination fees and break-up charges",
        "intellectual property ownership and licensing terms",
    ],
    "mixed": [
        "regulatory compliance and risk assessment procedures",
        "audit committee charter responsibilities",
        "material adverse effect clauses in merger agreements",
    ],
}

# Phrase query
PHRASE_QUERIES = [
    '"consolidated statements of cash flows"',
    '"net cash provided by operating activities"',
]

# =============================================================================
# Evaluation
# =============================================================================
EVAL_K_VALUES = [1, 5, 10, 20]
RANDOM_SEED = 42
