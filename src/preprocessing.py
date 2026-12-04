"""
Phase 1: Text Preprocessing Module
Handles tokenization, normalization, stopword removal, and stemming/lemmatization
for financial and legal documents.
"""
import re
import string
import os

# Built-in English stopwords as fallback
BUILTIN_STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
    "yours", "yourself", "yourselves", "what", "which", "who", "whom",
    "this", "that", "these", "those", "am", "is", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "having", "do", "does", "did", "doing",
    "a", "an", "the", "and", "but", "if", "or", "because", "as", "until", "while",
    "of", "at", "by", "for", "with", "about", "against", "between", "into",
    "through", "during", "before", "after", "above", "below", "to", "from",
    "up", "down", "in", "out", "on", "off", "over", "under", "again", "further",
    "then", "once", "here", "there", "when", "where", "why", "how", "all", "any",
    "both", "each", "few", "more", "most", "other", "some", "such", "no", "nor",
    "not", "only", "own", "same", "so", "than", "too", "very", "s", "t", "can",
    "will", "just", "don", "should", "now", "d", "ll", "m", "o", "re", "ve",
    "y", "ain", "aren", "couldn", "didn", "doesn", "hadn", "hasn", "haven",
    "isn", "ma", "mightn", "mustn", "needn", "shouldn", "wasn", "weren",
    "won", "wouldn",
}

# Try to initialize NLTK components without triggering download attempts
STOPWORDS_AVAILABLE = False
LEMMATIZER_AVAILABLE = False
STEMMER_AVAILABLE = False
TOKENIZER_AVAILABLE = False

try:
    from nltk.corpus import stopwords as _nltk_stopwords
    _sw = _nltk_stopwords.words('english')
    STOPWORDS_AVAILABLE = True
except Exception:
    pass

try:
    from nltk.stem import WordNetLemmatizer as _WNL
    _test_lem = _WNL()
    _test_lem.lemmatize('test')
    LEMMATIZER_AVAILABLE = True
except Exception:
    pass

try:
    from nltk.stem import PorterStemmer as _PS
    _test_ps = _PS()
    _test_ps.stem('test')
    STEMMER_AVAILABLE = True
except Exception:
    pass

try:
    from nltk.tokenize import word_tokenize as _wt
    _wt('test')
    TOKENIZER_AVAILABLE = True
except Exception:
    pass


class SimpleStemmer:
    """Simple rule-based stemmer as fallback."""
    SUFFIXES = ['ing', 'edly', 'ed', 'ly', 'es', 's', 'ment', 'ness', 'tion', 'ies']

    def stem(self, word):
        for suffix in self.SUFFIXES:
            if word.endswith(suffix) and len(word) > len(suffix) + 2:
                return word[:-len(suffix)]
        return word


import config


class TextPreprocessor:
    """
    A comprehensive text preprocessor for financial and legal documents.
    Supports multiple levels of processing.
    """

    def __init__(self,
                 lowercase=True,
                 remove_punctuation=True,
                 remove_stopwords=True,
                 use_stemming=False,
                 use_lemmatization=True,
                 custom_stopwords=None,
                 min_token_length=2,
                 max_token_length=50):
        self.lowercase = lowercase
        self.remove_punctuation = remove_punctuation
        self.remove_stopwords = remove_stopwords
        self.use_stemming = use_stemming
        self.use_lemmatization = use_lemmatization
        self.min_token_length = min_token_length
        self.max_token_length = max_token_length

        # Initialize stemmer
        if use_stemming:
            if STEMMER_AVAILABLE:
                from nltk.stem import PorterStemmer
                self.stemmer = PorterStemmer()
            else:
                self.stemmer = SimpleStemmer()
        else:
            self.stemmer = None

        # Initialize lemmatizer
        if use_lemmatization and LEMMATIZER_AVAILABLE:
            from nltk.stem import WordNetLemmatizer
            self.lemmatizer = WordNetLemmatizer()
        else:
            self.lemmatizer = None
            if use_lemmatization:
                print("WARNING: WordNet lemmatizer not available. Using stemmer instead.")
                self.use_lemmatization = False
                if STEMMER_AVAILABLE:
                    from nltk.stem import PorterStemmer
                    self.stemmer = PorterStemmer()
                else:
                    self.stemmer = SimpleStemmer()

        # Build stopwords set
        self.stopwords = set()
        if remove_stopwords:
            if STOPWORDS_AVAILABLE:
                from nltk.corpus import stopwords
                self.stopwords = set(stopwords.words('english'))
            else:
                self.stopwords = BUILTIN_STOPWORDS.copy()

        # Add custom stopwords
        if custom_stopwords:
            self.stopwords.update(custom_stopwords)
        else:
            self.stopwords.update(config.CUSTOM_STOPWORDS)

    def tokenize(self, text):
        """Tokenize text into words."""
        if TOKENIZER_AVAILABLE:
            try:
                from nltk.tokenize import word_tokenize
                tokens = word_tokenize(text)
                return tokens
            except Exception:
                pass
        return re.findall(r'\b\w+\b', text)

    def normalize_token(self, token):
        """Normalize a single token: lowercase, remove punctuation."""
        if self.lowercase:
            token = token.lower()
        if self.remove_punctuation:
            token = token.strip(string.punctuation)
        return token

    def is_stopword(self, token):
        """Check if a token is a stopword."""
        return token.lower() in self.stopwords

    def should_keep_token(self, token):
        """Check if a token should be kept based on length criteria."""
        if not token:
            return False
        if len(token) < self.min_token_length:
            return False
        if len(token) > self.max_token_length:
            return False
        return True

    def process_token(self, token):
        """Apply stemming/lemmatization to a token."""
        if self.stemmer:
            token = self.stemmer.stem(token)
        elif self.lemmatizer:
            token = self.lemmatizer.lemmatize(token, pos='n')
            token = self.lemmatizer.lemmatize(token, pos='v')
        return token

    def preprocess(self, text, for_indexing=True):
        """
        Full preprocessing pipeline.

        Args:
            text: Input text
            for_indexing: If True, apply full preprocessing (stopword removal, stemming).

        Returns:
            List of processed tokens
        """
        if not text or not str(text).strip():
            return []

        text = str(text)

        # Handle financial/legal-specific patterns
        text = re.sub(r'\$[\d,]+(?:\.\d+)?', ' CURRENCY ', text)
        text = re.sub(r'\d+\.\d+%', ' PERCENT ', text)
        text = re.sub(r'\d+%', ' PERCENT ', text)
        text = re.sub(r'Section\s+\d+\.\d+', ' SECTION ', text, flags=re.IGNORECASE)
        text = re.sub(r'Article\s+\d+', ' ARTICLE ', text, flags=re.IGNORECASE)

        # Step 1: Tokenization
        tokens = self.tokenize(text)

        # Step 2: Normalization
        tokens = [self.normalize_token(t) for t in tokens]

        # Step 3: Filter and validate
        tokens = [t for t in tokens if t and self.should_keep_token(t)]

        # Step 4: Stopword removal
        if self.remove_stopwords:
            tokens = [t for t in tokens if not self.is_stopword(t)]

        # Step 5: Stemming or Lemmatization
        if self.stemmer:
            tokens = [self.stemmer.stem(t) for t in tokens]
        elif self.lemmatizer:
            tokens = [self.lemmatizer.lemmatize(t, pos='n') for t in tokens]
            tokens = [self.lemmatizer.lemmatize(t, pos='v') for t in tokens]

        return tokens

    def get_vocabulary_stats(self, documents):
        """Get vocabulary statistics from a list of documents."""
        vocab = set()
        total_tokens = 0
        for doc in documents:
            tokens = self.preprocess(doc.text)
            vocab.update(tokens)
            total_tokens += len(tokens)
        return {
            'vocab_size': len(vocab),
            'total_tokens': total_tokens,
            'avg_doc_length': total_tokens / len(documents) if documents else 0,
            'sample_vocab': sorted(list(vocab))[:20],
        }


def preprocess_financial_legal_text(text, preprocessor=None):
    """Specialized preprocessing for financial and legal text."""
    if preprocessor is None:
        preprocessor = TextPreprocessor(
            use_stemming=False,
            use_lemmatization=True,
            custom_stopwords=config.CUSTOM_STOPWORDS,
        )
    return preprocessor.preprocess(text, for_indexing=True)


if __name__ == "__main__":
    preprocessor = TextPreprocessor()

    sample_texts = [
        "The consolidated statements of cash flows show significant revenue growth.",
        "Indemnification obligations and breach of contract remedies are outlined in Section 12.",
        "Quarterly revenue growth and operating margin guidance exceeded expectations.",
    ]

    print("=== Text Preprocessing Demo ===")
    print(f"Stopwords: {STOPWORDS_AVAILABLE}, Stemmer: {STEMMER_AVAILABLE}, "
          f"Lemmatizer: {LEMMATIZER_AVAILABLE}, Tokenizer: {TOKENIZER_AVAILABLE}")
    print()

    for text in sample_texts:
        tokens = preprocessor.preprocess(text)
        print(f"Original: {text}")
        print(f"Tokens: {tokens}")
        print()
