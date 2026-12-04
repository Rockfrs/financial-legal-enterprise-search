"""
Data Loader Module
Handles loading and processing of the MMDocIR/MMDocRAG dataset from HuggingFace,
with fallback to synthetic financial/legal data for offline/demonstration purposes.
"""
import os
import json
import random
import logging
from datetime import datetime
from collections import defaultdict

import config
from src.indexing import Document
from src.multimodal import MultimodalDocument

logger = logging.getLogger(__name__)

# Set environment variables before importing datasets library
# Only set proxy if not already configured by the system
# This allows the code to work both in corporate networks and elsewhere

# Only set proxy env vars if not already set by the system
if 'HTTP_PROXY' not in os.environ and 'http_proxy' not in os.environ:
    # Don't set proxy by default - let system handle it
    pass

if 'HTTPS_PROXY' not in os.environ and 'https_proxy' not in os.environ:
    # Don't set proxy by default - let system handle it
    pass

os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')


class MMDocIRDataLoader:
    """
    Loads and processes the MMDocIR/MMDocRAG dataset for enterprise search.
    Dataset: https://huggingface.co/datasets/MMDocIR/MMDocRAG
    
    The MMDocRAG dataset contains:
    - q_id: Query identifier
    - doc_name: Document identifier
    - domain: Document domain (research report, financial, etc.)
    - question: Search query
    - text_quotes: Relevant text passages with actual content
    - img_quotes: Relevant images/descriptions
    - gold_quotes: IDs of gold-standard relevant passages
    - answer_short: Short answer
    - answer_interleaved: Full answer
    """

    # Domain-specific document templates for synthetic generation (fallback)
    FINANCIAL_TEMPLATES = [
        ("Fiscal Year Report",
         "The consolidated statements of cash flows for the fiscal year ended December 31, 2023, "
         "show net cash provided by operating activities of $2.3 billion, representing a 15% increase "
         "compared to the prior year. The quarterly revenue growth and operating margin guidance "
         "for Q1 2024 indicates continued positive momentum across all business segments. "
         "Operating margin improved from 18.2% to 19.5% year-over-year, driven by cost optimization "
         "initiatives and favorable product mix."),

        ("SEC Form 10-K Annual Report",
         "Item 8. Financial Statements and Supplementary Data. The consolidated balance sheets, "
         "statements of cash flows, and statements of stockholders' equity are included herein. "
         "Net income for the fiscal year ended December 31, 2023, was $1.2 billion, or $3.45 per "
         "diluted share, compared to $980 million, or $2.87 per diluted share in the prior year. "
         "Total assets increased to $15.7 billion from $13.4 billion in the previous fiscal year."),

        ("Quarterly Earnings Report",
         "The company reported quarterly revenue of $4.2 billion, representing 8.3% year-over-year "
         "growth. Operating margin guidance for the next quarter is projected at 19-21%. "
         "Earnings per share of $1.12 exceeded the consensus estimate of $0.98. "
         "Cash dividends of $0.36 per share were declared and will be paid on March 15, 2024. "
         "The debt-to-equity ratio improved from 0.45 to 0.38, indicating strengthened balance sheet."),

        ("Annual Financial Statements",
         "Consolidated statements of cash flows present the cash flows from operating, investing, "
         "and financing activities. The debt-to-equity ratio improved from 0.45 to 0.38, indicating "
         "strengthened balance sheet positioning. Liquidity remains robust with $3.2 billion in "
         "cash and cash equivalents and $2.8 billion available under the credit facility. "
         "The company maintains a strong credit rating with stable outlook from rating agencies."),

        ("Proxy Statement",
         "The annual meeting of stockholders will be held on May 15, 2024. Proposal 1: Election of "
         "Directors. Proposal 2: Advisory vote on executive compensation. The audit committee has "
         "reviewed and discussed the consolidated financial statements with management and the "
         "independent registered public accounting firm. All financial statement amounts are "
         "presented in millions of dollars unless otherwise noted."),

        ("Investor Relations Presentation",
         "Year-over-year net income trends show consistent growth across all quarters. Q1: $280M, "
         "Q2: $310M, Q3: $345M, Q4: $390M. Supporting financial chart evidence indicates strong "
         "momentum in the technology sector. Operating cash flow reached $1.8 billion, up 22% from "
         "the prior year period. Gross margin expanded to 65.2% from 62.8% in the previous year."),

        ("Credit Rating Report",
         "The company's credit rating was affirmed at AA- by Standard & Poor's, citing strong "
         "financial performance and disciplined capital allocation. The dividend payout ratio "
         "of 32% reflects commitment to returning value to shareholders while maintaining "
         "investment-grade status and adequate liquidity reserves. The interest coverage ratio "
         "exceeded 15.0x, demonstrating strong ability to service debt obligations."),

        ("Form 8-K Filing",
         "Item 1.01 - Entry into a Material Definitive Agreement. The company has entered into "
         "a definitive merger agreement with the acquiring entity for a purchase price of $125 "
         "per share in cash. The agreement includes termination fees of $500 million and "
         "break-up charges as specified in the transaction documents. The transaction is "
         "expected to close in the second quarter of 2024, subject to stockholder approval."),

        ("Risk Factors Disclosure",
         "Item 1A. Risk Factors. The company's business operations are subject to various risks "
         "including market risk, credit risk, operational risk, and regulatory compliance risk. "
         "Foreign exchange rate fluctuations may impact reported results. Compliance with SEC "
         "regulations and Sarbanes-Oxley Act requirements involves significant costs and resources. "
         "The company hedges currency exposure using forward contracts to mitigate foreign exchange risk."),

        ("Cash Flow Statement Analysis",
         "Net cash provided by operating activities was $2.3 billion for the fiscal year ended "
         "December 31, 2023, compared to $1.8 billion in the prior year, an increase of 28%. "
         "Investing activities used $1.1 billion primarily for capital expenditures and acquisitions. "
         "Financing activities provided $800 million from long-term debt issuances offset by "
         "dividend payments of $420 million. The consolidated statements of cash flows are "
         "prepared in accordance with U.S. generally accepted accounting principles."),

        ("Quarterly Report Form 10-Q",
         "The unaudited consolidated financial statements included herein are presented in "
         "accordance with Form 10-Q. First quarter revenue of $3.8 billion represents 6.2% "
         "growth over the same period last year. Gross profit margin of 64.1% improved from "
         "61.8% in the prior year. Operating expenses decreased by 4.5% primarily due to "
         "efficiency initiatives. The company expects full-year operating margin to be in the "
         "range of 18% to 20%."),

        ("Annual Report 20-F",
         "Foreign private issuer's annual report on Form 20-F for fiscal year ending December 31, 2023. "
         "Consolidated financial statements prepared in accordance with IFRS. Revenue of 15.7 billion "
         "euros, an increase of 12% year-over-year. Operating income of 3.2 billion euros. "
         "The consolidated statements of cash flows show operating cash flow of 2.8 billion euros. "
         "Dividend per share recommended at 1.25 euros."),
    ]

    LEGAL_TEMPLATES = [
        ("Master Service Agreement",
         "This Master Service Agreement is entered into as of January 1, 2024. "
         "Indemnification obligations and breach of contract remedies are set forth "
         "in Sections 12.1 through 12.5. Either party may terminate this agreement "
         "for cause upon 30 days written notice if the other party materially breaches "
         "any provision and fails to cure such breach within the cure period. "
         "The governing law governing this agreement shall be the laws of the State of New York."),

        ("Non-Disclosure Agreement",
         "The parties agree to keep confidential and not disclose any confidential "
         "information, trade secrets, or proprietary data. Confidentiality and "
         "non-disclosure clauses extend to all affiliates and representatives. "
         "This agreement shall remain in effect for a period of three years from "
         "the effective date. Governing law is Delaware general corporation law. "
         "All confidential information shall be clearly marked as confidential."),

        ("Asset Purchase Agreement",
         "This Asset Purchase Agreement covers the sale of substantially all assets "
         "of the selling company. Representations and warranties include financial "
         "statements, tax matters, and title to assets. Material adverse effect "
         "clauses allow termination if material adverse changes occur. The escrow "
         "holds 10% of the purchase price for 18 months post-closing. "
         "The transaction is subject to regulatory approval and shareholder vote."),

        ("Supply Chain Agreement",
         "Force majeure provisions in this supply chain agreement provide relief from "
         "performance obligations during acts of God, war, strikes, pandemics, and "
         "other events beyond reasonable control. Notice provisions require written "
         "notification within 5 business days of the force majeure event. "
         "The agreement has a term of 3 years with automatic renewal provisions. "
         "Termination fees and break-up charges are specified in Section 15.2."),

        ("Employment Agreement",
         "This employment agreement sets forth the terms of employment including "
         "base salary, bonus eligibility, and equity compensation. Non-compete and "
         "non-solicitation obligations restrict the employee from competing with "
         "the business for a period of 12 months post-termination. "
         "Intellectual property ownership of all work product is assigned to the company. "
         "The agreement includes arbitration provisions for dispute resolution."),

        ("Lease Agreement",
         "This commercial lease agreement is for office space at 123 Business Park Drive. "
         "The lease term is 5 years with two 5-year renewal options. "
         "Tenant improvement allowance of $50 per square foot is provided. "
         "Annual rent escalations are 3% per year. Assignment provisions allow "
         "transfer with landlord consent not to be unreasonably withheld. "
         "The tenant shall maintain comprehensive general liability insurance."),

        ("Shareholders Agreement",
         "This shareholders agreement governs the rights and obligations of the parties. "
         "Drag-along and tag-along rights are included. Preemptive rights protect "
         "against dilution. Board composition and voting rights are specified. "
         "Transfer restrictions apply to all shares. Governing law is New York law. "
         "The agreement includes anti-dilution protection provisions."),

        ("Patent License Agreement",
         "This patent license agreement grants non-exclusive rights to use patented "
         "technologies. Royalties are based on net sales at 5%. Intellectual property "
         "ownership remains with the licensor. Term is 10 years with option to extend. "
         "Termination for cause is permitted for material breach with 60 days cure period. "
         "The licensee shall have right to sublicense to affiliates."),

        ("Credit Agreement",
         "This credit agreement provides a revolving credit facility of $2 billion. "
         "Interest rates are based on LIBOR plus applicable margin. Financial covenants "
         "include leverage ratio, interest coverage ratio, and minimum cash flow tests. "
         "Events of default include payment defaults, representation breaches, "
         "insolvency, and change of control. The lenders have security interest in "
         "substantially all assets of the borrower."),

        ("Underwriting Agreement",
         "This underwriting agreement covers the public offering of shares. "
         "Representations and warranties include registration statement accuracy, "
         "pricing integrity, and market compliance. Indemnification covers "
         "liabilities to investors and IPO participants. The agreement provides "
         "lock-up restrictions for 180 days post-closing. Underwriters have "
         "right to indemnification for material breaches of representations."),

        ("Indemnification Agreement",
         "This indemnification agreement provides for the indemnification of officers "
         "and directors against liabilities arising from corporate activities. The "
         "indemnification obligations extend to reasonable expenses, judgments, fines, "
         "and settlements incurred in connection with any proceeding. The company's "
         "certificate of incorporation limits director liability to the fullest extent "
         "permitted by Delaware law. Breach of contract remedies include specific "
         "performance and monetary damages."),

        ("Merger Agreement",
         "This merger agreement is made as of March 15, 2024 between the parties. "
         "The merger consideration is $150 per share in cash. Material adverse effect "
         "clauses are defined in Article II, Section 2.01. The agreement includes "
         "fiduciary duties of the board of directors. Termination fees are $750 million "
         "if the agreement is terminated for superior proposals. The surviving "
         "corporation will continue the business operations."),
    ]

    # Keywords to map MMDocRAG domains to financial/legal categories
    FINANCIAL_DOMAINS = ['Financial', 'SEC', '10-K', '10-Q', 'Annual', 'Quarterly', 'Earnings', 'Cash Flow',
                         'Revenue', 'Income', 'Dividend', 'Debt', 'Liquidity', 'Balance Sheet', 'Investor']

    def __init__(self, max_docs: int = None):
        self.max_docs = max_docs or config.MAX_DOCS
        self.dataset = None

    def load_from_mmdocrag(self, max_examples: int = 1000) -> tuple:
        """
        Load real data from the MMDocRAG dataset.
        Returns (documents, queries, relevance_judgments).
        
        The MMDocRAG dataset contains questions, document content (text_quotes),
        and gold-standard relevant passage references.
        """
        try:
            from datasets import load_dataset
            import itertools

            print(f"Loading MMDocRAG dataset (streaming)...")
            ds = load_dataset('MMDocIR/MMDocRAG', split='test', streaming=True)

            documents = []
            doc_map = {}  # doc_name -> Document
            queries = []
            relevance = {}  # query_id -> {'query': str, 'relevant_docs': set}

            # Process streaming examples
            for i, ex in enumerate(itertools.islice(ds, max_examples)):
                doc_name = ex.get('doc_name', f'unknown_{i}')
                question = ex.get('question', '').strip()
                domain = ex.get('domain', 'unknown')
                gold_quotes = ex.get('gold_quotes', [])
                text_quotes = ex.get('text_quotes', [])
                img_quotes = ex.get('img_quotes', [])

                if not question:
                    continue

                # Build document text from text_quotes
                doc_text_parts = []
                doc_image_paths = []

                # Extract text from text_quotes
                for quote in text_quotes:
                    text_content = quote.get('text', '')
                    if text_content:
                        doc_text_parts.append(text_content)

                # Extract text/image from img_quotes
                for quote in img_quotes:
                    img_path = quote.get('img_path', '')
                    img_desc = quote.get('img_description', '')
                    if img_desc:
                        doc_text_parts.append(img_desc)
                    if img_path:
                        doc_image_paths.append(img_path)

                doc_text = ' '.join(doc_text_parts) if doc_text_parts else question
                doc_title = doc_name.replace('_', ' ').title()[:100]

                # Determine domain category
                doc_type = 'general_document'
                for term in self.FINANCIAL_DOMAINS:
                    if term.lower() in domain.lower():
                        doc_type = 'financial_report'
                        break

                # Create or update document
                if doc_name not in doc_map:
                    doc = Document(
                        doc_id=f'mmdoc_{doc_name}',
                        text=doc_text[:2000],  # Truncate for efficiency
                        title=doc_title,
                        doc_type=doc_type,
                        source='MMDocRAG',
                        metadata={
                            'domain': domain,
                            'original_doc_name': doc_name,
                            'has_images': len(doc_image_paths) > 0,
                        },
                        image_path=doc_image_paths[0] if doc_image_paths else None,
                    )
                    doc_map[doc_name] = doc
                    documents.append(doc)
                else:
                    # Append more content to existing document
                    existing = doc_map[doc_name]
                    existing.text += ' ' + doc_text[:500]
                    existing.text = existing.text[:2000]

                # Create query with relevance judgment
                query_id = f"mmdoc_q{i}"
                # Relevant docs are those where gold_quotes reference passages from this doc_name
                relevant_doc_id = f'mmdoc_{doc_name}'

                queries.append({
                    'query_id': query_id,
                    'query': question,
                    'domain': domain,
                    'relevant_doc_id': relevant_doc_id,
                    'gold_quotes': gold_quotes,
                    'answer': ex.get('answer_short', []),
                })

            # Build relevance judgments
            # Group queries by their source document for proper relevance
            doc_to_queries = defaultdict(list)
            for q in queries:
                doc_to_queries[q['relevant_doc_id']].append(q)

            relevance = {}
            for q in queries:
                # Primary relevant doc is the original document
                relevant_docs = {q['relevant_doc_id']}

                # Find documents that share the same domain and have overlapping keywords
                # Use a higher threshold for relevance
                query_terms = set(q['query'].lower().split())
                query_terms = {t for t in query_terms if len(t) > 3}  # Filter short terms

                for doc in documents:
                    if doc.doc_id == q['relevant_doc_id']:
                        continue

                    doc_terms = set(doc.text.lower().split())
                    doc_terms = {t for t in doc_terms if len(t) > 3}
                    overlap = query_terms & doc_terms

                    # Require higher overlap threshold - at least 50% of query terms
                    # AND the documents must share the same domain
                    if len(query_terms) > 0 and len(overlap) / len(query_terms) >= 0.5:
                        # Only add same-domain docs as relevant
                        if doc.metadata.get('domain') == q['domain']:
                            relevant_docs.add(doc.doc_id)

                # Limit to at most 10 relevant docs for clean evaluation
                if len(relevant_docs) > 10:
                    relevant_docs = set(list(relevant_docs)[:10])

                relevance[q['query_id']] = {
                    'query': q['query'],
                    'relevant_docs': relevant_docs,
                }

            print(f"Loaded {len(documents)} documents from MMDocRAG")
            print(f"Created {len(relevance)} query-relevance pairs")

            return documents, relevance

        except Exception as e:
            print(f"Failed to load MMDocRAG dataset: {e}")
            import traceback
            traceback.print_exc()
            return None, None

    def generate_documents(self, num_docs: int = None,
                           ratio_financial: float = 0.6) -> list:
        """
        Generate synthetic financial and legal documents.
        Used as a fallback when MMDocIR/MMDocRAG datasets are unavailable.

        Args:
            num_docs: Number of documents to generate
            ratio_financial: Ratio of financial to legal documents

        Returns:
            List of Document objects
        """
        if num_docs is None:
            num_docs = self.max_docs

        random.seed(config.RANDOM_SEED)
        documents = []

        financial_count = int(num_docs * ratio_financial)
        legal_count = num_docs - financial_count

        # Generate financial documents
        for i in range(financial_count):
            title, text = random.choice(self.FINANCIAL_TEMPLATES)
            doc = Document(
                doc_id=f"fin_{i:04d}",
                text=text,
                title=title,
                doc_type="financial_report",
                source="Synthetic Financial Data Generator",
                metadata={
                    'domain': 'financial',
                    'doc_type_detailed': title,
                    'index': i,
                },
                image_path=None,
            )
            documents.append(doc)

        # Generate legal documents
        for i in range(legal_count):
            title, text = random.choice(self.LEGAL_TEMPLATES)
            doc = Document(
                doc_id=f"legal_{i:04d}",
                text=text,
                title=title,
                doc_type="legal_document",
                source="Synthetic Legal Data Generator",
                metadata={
                    'domain': 'legal',
                    'doc_type_detailed': title,
                    'index': i + financial_count,
                },
                image_path=None,
            )
            documents.append(doc)

        # Shuffle to mix financial and legal documents
        random.shuffle(documents)

        print(f"Generated {len(documents)} documents ({financial_count} financial, {legal_count} legal)")
        return documents

    def create_ground_truth(self, documents: list) -> dict:
        """
        Create ground truth relevance judgments for evaluation.
        Maps query IDs to relevant document IDs.

        Args:
            documents: List of Document objects

        Returns:
            Dictionary: {query_id: {'query': str, 'relevant_docs': set}}
        """
        ground_truth = {}

        # Custom financial/legal queries with relevance patterns
        topic_queries = [
            ("q1_fin", "quarterly revenue growth and operating margin guidance",
             ["Fiscal Year Report", "Quarterly Earnings Report",
              "Investor Relations Presentation", "Quarterly Report Form 10-Q",
              "Annual Report 20-F"]),

            ("q2_fin", "consolidated statements of cash flows",
             ["Annual Financial Statements", "SEC Form 10-K Annual Report",
              "Fiscal Year Report", "Cash Flow Statement Analysis"]),

            ("q3_fin", "year-over-year net income trends with supporting financial chart evidence",
             ["Investor Relations Presentation", "Fiscal Year Report",
              "Quarterly Earnings Report", "Annual Financial Statements"]),

            ("q4_fin", "debt to equity ratio and liquidity position",
             ["Quarterly Earnings Report", "Annual Financial Statements",
              "Fiscal Year Report", "Credit Rating Report"]),

            ("q5_fin", "earnings per share and dividend payments",
             ["Quarterly Earnings Report", "Credit Rating Report",
              "SEC Form 10-K Annual Report", "Annual Report 20-F"]),

            ("q6_fin", "audit committee charter responsibilities",
             ["Proxy Statement", "SEC Form 10-K Annual Report"]),

            ("q7_legal", "indemnification obligations and breach of contract remedies",
             ["Master Service Agreement", "Indemnification Agreement",
              "Underwriting Agreement", "Merger Agreement"]),

            ("q8_legal", "force majeure provisions in supply chain agreements",
             ["Supply Chain Agreement", "Master Service Agreement"]),

            ("q9_legal", "confidentiality and non-disclosure clauses",
             ["Non-Disclosure Agreement", "Employment Agreement",
              "Shareholders Agreement"]),

            ("q10_legal", "material adverse effect clauses in merger agreements",
             ["Asset Purchase Agreement", "Merger Agreement"]),

            ("q11_legal", "intellectual property ownership and licensing terms",
             ["Employment Agreement", "Patent License Agreement"]),

            ("q12_legal", "termination fees and break-up charges",
             ["Supply Chain Agreement", "Form 8-K Filing", "Underwriting Agreement"]),

            ("q13_mixed", "regulatory compliance and risk assessment procedures",
             ["Risk Factors Disclosure", "Credit Agreement",
              "SEC Form 10-K Annual Report"]),

            ("q14_mixed", "financial covenant compliance and credit facility terms",
             ["Credit Agreement", "Annual Financial Statements"]),
        ]

        for query_id, query_text, relevant_titles in topic_queries:
            relevant_doc_ids = set()
            for doc in documents:
                if doc.title in relevant_titles:
                    relevant_doc_ids.add(doc.doc_id)

            # Ensure we have at least some relevant docs
            if not relevant_doc_ids:
                # Fall back to keyword matching
                for doc in documents:
                    if any(term.lower() in doc.text.lower() for term in query_text.split()):
                        relevant_doc_ids.add(doc.doc_id)

            ground_truth[query_id] = {
                'query': query_text,
                'relevant_docs': relevant_doc_ids,
            }

        return ground_truth

    def get_example_queries(self) -> dict:
        """Return example queries from the assignment."""
        return config.EXAMPLE_QUERIES


def load_data() -> tuple:
    """
    Main data loading function.
    Attempts to load from MMDocRAG. Does NOT fall back to synthetic generation.
    Returns (documents, ground_truth, example_queries)
    
    Raises:
        ConnectionError: If MMDocRAG dataset cannot be loaded.
    """
    loader = MMDocIRDataLoader()

    # Try loading from MMDocRAG
    documents, ground_truth = loader.load_from_mmdocrag(max_examples=5000)

    if documents is None:
        # Do NOT fall back - raise an error to indicate MMDocRAG is required
        raise ConnectionError(
            "MMDocRAG dataset is unavailable. Please check your network connection. "
            "The fallback to synthetic data has been disabled per configuration."
        )

    # Use MMDocRAG-based ground truth
    ground_truth = ground_truth

    # Get example queries
    example_queries = loader.get_example_queries()

    return documents, ground_truth, example_queries


def load_data_for_evaluation(num_docs: int = None) -> tuple:
    """
    Load data specifically for evaluation.
    Uses ONLY MMDocRAG - does NOT fall back to synthetic documents.
    
    Args:
        num_docs: Maximum number of documents to load
        
    Returns:
        (documents, ground_truth, example_queries)
        
    Raises:
        ConnectionError: If MMDocRAG dataset cannot be loaded.
    """
    loader = MMDocIRDataLoader(max_docs=num_docs)

    # Try loading from MMDocRAG
    documents, ground_truth = loader.load_from_mmdocrag(max_examples=5000)

    if documents is None or len(documents) == 0:
        # Do NOT fall back - raise an error to indicate MMDocRAG is required
        raise ConnectionError(
            "MMDocRAG dataset is unavailable. Please check your network connection. "
            "The fallback to synthetic data has been disabled per configuration."
        )

    # Ensure we have enough documents
    if num_docs and len(documents) > num_docs:
        documents = documents[:num_docs]

    # Ensure ground_truth references exist
    # Remove queries that reference non-existent docs
    doc_ids = {d.doc_id for d in documents}
    cleaned_gt = {}
    for qid, qinfo in ground_truth.items():
        relevant = qinfo['relevant_docs'] & doc_ids
        if relevant:
            cleaned_gt[qid] = {
                'query': qinfo['query'],
                'relevant_docs': relevant,
            }

    if not cleaned_gt:
        raise ValueError("No valid ground truth queries found in MMDocRAG dataset")

    example_queries = loader.get_example_queries()

    return documents, cleaned_gt, example_queries


if __name__ == "__main__":
    documents, gt, queries = load_data()
    print(f"\nLoaded {len(documents)} documents")
    print(f"Created {len(gt)} query-groundtruth pairs")
    print(f"Example queries: {len(queries)} categories")