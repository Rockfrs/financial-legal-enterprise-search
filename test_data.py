"""Quick test of data loading."""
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

import config
from src.data_loader import MMDocIRDataLoader

# Load data
loader = MMDocIRDataLoader(max_docs=50)
documents = loader.generate_documents(50)
ground_truth = loader.create_ground_truth(documents)

print(f'Generated {len(documents)} documents')
print(f'Created {len(ground_truth)} query pairs')

# Show some stats
domains = {}
for doc in documents:
    d = doc.metadata.get('domain', 'unknown')
    domains[d] = domains.get(d, 0) + 1
print(f'Domain distribution: {domains}')

# Show sample documents
for doc in documents[:3]:
    print(f'\n{doc.doc_id}: {doc.title} ({doc.doc_type})')
    print(f'  Text: {doc.text[:100]}...')

# Show sample ground truth
for qid, qinfo in list(ground_truth.items())[:3]:
    print(f'\n{qid}: "{qinfo["query"]}"')
    print(f'  Relevant docs: {qinfo["relevant_docs"]}')
