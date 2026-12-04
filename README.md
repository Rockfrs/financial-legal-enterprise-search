# Financial & Legal Enterprise Search Engine

A comprehensive IR pipeline implementing all 5 phases of enterprise search:

## Phases
1. **Classical IR** - Boolean, TF-IDF, BM25, Phrase Queries
2. **Dense Retrieval** - Sentence-BERT embeddings with cosine similarity
3. **ColBERT** - Token-level late interaction with MaxSim scoring
4. **Re-ranking** - Cross-encoder two-stage pipeline (BM25 to CE)
5. **Multimodal** - CLIP embeddings with early/late fusion

## Dataset
Real MMDocRAG documents from HuggingFace MMDocIR collection (financial reports, SEC filings, legal documents).

## Models
- sentence-transformers/all-MiniLM-L6-v2 (384-dim)
- openai/clip-vit-base-patch32 (512-dim)
- cross-encoder/ms-marco-MiniLM-L-6-v2

## Installation

pip install -r requirements.txt

## Usage

### Run full pipeline
python main.py

### Jupyter Notebook
jupyter notebook enterprise_search_engine.ipynb

### Generate report
python generate_report.py

## Project Structure
src/                   # Source modules
  classical_retrieval.py
  data_loader.py
  dense_retrieval.py
  evaluation.py
  indexing.py
  multimodal.py
  preprocessing.py
  reranker.py
config.py              # Configuration
main.py                # Main entry point
enterprise_search_engine.ipynb  # Jupyter notebook
generate_report.py     # Report generation
test_*.py              # Test files
