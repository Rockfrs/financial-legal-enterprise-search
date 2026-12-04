"""
Phase 5: Multimodal Extension Module
Handles text and image embeddings for multimodal retrieval.
Implements early fusion and late fusion strategies.

Supports:
- Text embeddings (Sentence-BERT / CLIP text encoder)
- Image embeddings (CLIP vision encoder)
- Early fusion (concatenated embeddings)
- Late fusion (score aggregation)
"""
import os
import pickle
import numpy as np

try:
    from sentence_transformers import SentenceTransformer
    MULTIMODAL_AVAILABLE = True
except ImportError:
    MULTIMODAL_AVAILABLE = False

# For image processing
try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

# For CLIP model from transformers
try:
    from transformers import CLIPModel, CLIPProcessor
    CLIP_AVAILABLE = True
except ImportError:
    CLIP_AVAILABLE = False

import config


class MultimodalEmbedder:
    """
    Multimodal embedder that produces embeddings for both text and images.
    Uses CLIP (Contrastive Language-Image Pre-training) for cross-modal
    embedding alignment.
    """

    def __init__(self, model_name: str = config.CLIP_MODEL_NAME):
        self.model_name = model_name
        self.model = None
        self.text_model = None
        self.image_model = None
        self.clip_model = None
        self.clip_processor = None
        self.embedding_dim = None

        if MULTIMODAL_AVAILABLE:
            print(f"Loading multimodal model: {model_name}")
            self.model = None
            self.clip_model = None
            self.clip_processor = None

            # First try sentence-transformers CLIP model
            try:
                self.model = SentenceTransformer(model_name)
                self.text_model = self.model
                self.image_model = self.model
                self.embedding_dim = self.model.get_sentence_embedding_dimension()
                print(f"Multimodal model loaded. Embedding dimension: {self.embedding_dim}")
            except Exception as e:
                print(f"Sentence-transformers CLIP model failed: {e}")

                # Try loading CLIP from transformers directly
                if CLIP_AVAILABLE:
                    try:
                        print(f"Trying CLIP from transformers: {config.CLIP_MODEL_NAME}")
                        self.clip_model = CLIPModel.from_pretrained(config.CLIP_MODEL_NAME)
                        self.clip_processor = CLIPProcessor.from_pretrained(config.CLIP_MODEL_NAME)
                        self.embedding_dim = self.clip_model.config.projection_dim
                        print(f"CLIP model loaded from transformers. Dim: {self.embedding_dim}")
                    except Exception as e2:
                        print(f"CLIP model also failed: {e2}")

                # Fall back to text-only model
                if self.model is None and self.clip_model is None:
                    try:
                        self.model = SentenceTransformer(config.DENSE_MODEL_NAME)
                        self.text_model = self.model
                        self.embedding_dim = self.model.get_sentence_embedding_dimension()
                        print(f"Fallback text model loaded. Embedding dim: {self.embedding_dim}")
                    except Exception as e3:
                        print(f"Fallback model also failed: {e3}")
                        self._setup_fallback()
        else:
            self._setup_fallback()

    def _setup_fallback(self):
        """Set up fallback using separate text and image encoders."""
        print("Setting up fallback multimodal embeddings...")

        self.model = None
        self.text_model = None
        self.clip_model = None
        self.clip_processor = None

        # Text encoder
        if MULTIMODAL_AVAILABLE:
            try:
                self.text_model = SentenceTransformer(config.DENSE_MODEL_NAME)
                self.embedding_dim = self.text_model.get_sentence_embedding_dimension()
            except:
                self.text_model = None
                self.embedding_dim = 384  # Default SBERT dimension
        else:
            self.embedding_dim = 384  # Default if no models available

        # Ensure embedding_dim is set even if text_model failed
        if self.embedding_dim is None:
            self.embedding_dim = 384

        # Image encoder using simple CNN features (placeholder)
        self.image_model = None
        self.image_dim = self.embedding_dim

        # Random projection for image features to text embedding space
        np.random.seed(config.RANDOM_SEED)
        self.image_projection = np.random.randn(512, self.embedding_dim) * 0.02

    def encode_text(self, text: str, normalize: bool = True) -> np.ndarray:
        """Encode text into an embedding vector."""
        text = str(text)[:512] if text else ""

        # Use CLIP model if available
        if self.clip_model is not None and self.clip_processor is not None:
            inputs = self.clip_processor(text=text, return_tensors="pt",
                                          truncation=True, padding=True, max_length=77)
            with __import__('torch').no_grad():
                outputs = self.clip_model.get_text_features(**inputs)
            embedding = outputs[0].cpu().numpy()
            if normalize:
                norm = np.linalg.norm(embedding)
                if norm > 0:
                    embedding = embedding / norm
            return embedding

        # Use sentence-transformers model
        if self.text_model is not None:
            embedding = self.text_model.encode(
                text[:512],  # Truncate
                convert_to_numpy=True,
                normalize_embeddings=normalize
            )
            return embedding
        else:
            # Fallback: hash-based embedding
            return self._hash_embedding(text)

    def encode_image(self, image_path: str, normalize: bool = True) -> np.ndarray:
        """
        Encode an image into an embedding vector.

        Args:
            image_path: Path to the image file
            normalize: Whether to normalize the embedding

        Returns:
            Image embedding vector
        """
        if image_path is None or not os.path.exists(image_path):
            return None

        # Use CLIP model from transformers if available
        if PIL_AVAILABLE and self.clip_model is not None and self.clip_processor is not None:
            try:
                import torch
                image = Image.open(image_path).convert('RGB')
                inputs = self.clip_processor(images=image, return_tensors="pt")
                with torch.no_grad():
                    outputs = self.clip_model.get_image_features(**inputs)
                embedding = outputs[0].cpu().numpy()

                if normalize:
                    norm = np.linalg.norm(embedding)
                    if norm > 0:
                        embedding = embedding / norm
                return embedding
            except Exception as e:
                print(f"CLIP image encoding failed for {image_path}: {e}")

        # Use sentence-transformers model
        if PIL_AVAILABLE and self.model is not None:
            try:
                image = Image.open(image_path).convert('RGB')
                image = image.resize((224, 224))
                embedding = self.model.encode(image, convert_to_numpy=True)

                if normalize:
                    norm = np.linalg.norm(embedding)
                    if norm > 0:
                        embedding = embedding / norm

                return embedding
            except Exception as e:
                print(f"Image encoding failed for {image_path}: {e}")
                return None
        elif PIL_AVAILABLE:
            # Fallback: extract simple image features
            try:
                image = Image.open(image_path).convert('RGB')
                image = image.resize((224, 224))
                # Simple histogram features
                img_array = np.array(image)
                features = []
                for channel in range(3):
                    hist, _ = np.histogram(img_array[:, :, channel], bins=64, range=(0, 256))
                    features.extend(hist / (img_array.shape[0] * img_array.shape[1]))
                features = np.array(features)

                # Project to embedding space
                embedding = features.reshape(1, -1)[:len(self.image_projection)] @ self.image_projection
                embedding = embedding.flatten()

                if normalize:
                    norm = np.linalg.norm(embedding)
                    if norm > 0:
                        embedding = embedding / norm

                return embedding
            except Exception as e:
                print(f"Fallback image encoding failed: {e}")
                return None
        else:
            return None

    def _hash_embedding(self, text: str, dim: int = None) -> np.ndarray:
        """Generate a hash-based embedding for text (fallback)."""
        if dim is None:
            dim = self.embedding_dim or 384

        embedding = np.zeros(dim)
        words = text.lower().split()

        for word in words:
            # Use stable hash
            h = hash(word) % (10**8)
            np.random.seed(h)
            embedding += np.random.randn(dim)

        if len(words) > 0:
            embedding = embedding / len(words)

        # Normalize
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm

        return embedding

    def encode_texts(self, texts: list, batch_size: int = 32, normalize: bool = True) -> np.ndarray:
        """Encode multiple texts into embeddings."""
        if self.clip_model is not None and self.clip_processor is not None:
            import torch
            embeddings = []
            for text in texts:
                emb = self.encode_text(text, normalize=normalize)
                embeddings.append(emb)
            return np.array(embeddings)

        if self.text_model is not None:
            embeddings = self.text_model.encode(
                [t[:512] for t in texts],
                batch_size=batch_size,
                convert_to_numpy=True,
                normalize_embeddings=normalize,
                show_progress_bar=False
            )
            return embeddings
        else:
            return np.array([self._hash_embedding(t) for t in texts])


class MultimodalDocument:
    """
    Represents a multimodal document with both text and image content.
    """

    def __init__(self, doc_id: str, text: str = "",
                 image_path: str = None,
                 title: str = "",
                 doc_type: str = "multimodal",
                 metadata: dict = None):
        self.doc_id = doc_id
        self.text = text
        self.image_path = image_path
        self.title = title
        self.doc_type = doc_type
        self.metadata = metadata or {}

        # Embeddings (computed on demand)
        self.text_embedding = None
        self.image_embedding = None
        self.fused_embedding = None

    def compute_embeddings(self, embedder: MultimodalEmbedder):
        """Compute text and image embeddings."""
        if self.text:
            self.text_embedding = embedder.encode_text(self.text)

        if self.image_path:
            self.image_embedding = embedder.encode_image(self.image_path)

        # Early fusion: concatenate embeddings
        if self.text_embedding is not None and self.image_embedding is not None:
            # Normalize each modality
            text_norm = self.text_embedding / (np.linalg.norm(self.text_embedding) + 1e-8)
            img_norm = self.image_embedding / (np.linalg.norm(self.image_embedding) + 1e-8)

            # Concatenate and normalize (early fusion)
            fused = np.concatenate([text_norm, img_norm])
            fused = fused / (np.linalg.norm(fused) + 1e-8)
            self.fused_embedding = fused

        elif self.text_embedding is not None:
            self.fused_embedding = self.text_embedding

        elif self.image_embedding is not None:
            self.fused_embedding = self.image_embedding

        return self


class MultimodalRetriever:
    """
    Multimodal retrieval system supporting:
    - Text-only retrieval
    - Image-only retrieval
    - Early fusion (concatenated embeddings)
    - Late fusion (score aggregation)
    """

    def __init__(self, embedder: MultimodalEmbedder = None):
        if embedder is None:
            embedder = MultimodalEmbedder()
        self.embedder = embedder
        self.documents = {}  # doc_id -> MultimodalDocument
        self.doc_ids = []
        self.text_embeddings = None
        self.image_embeddings = None  # dict of doc_id -> embedding
        self.fused_embeddings = None

    def add_documents(self, documents: list):
        """Add multimodal documents and compute their embeddings."""
        print(f"Processing {len(documents)} multimodal documents...")

        text_embeddings = []
        fused_embeddings = []
        image_embeddings = {}

        for doc in documents:
            self.documents[doc.doc_id] = doc
            self.doc_ids.append(doc.doc_id)

            # Compute embeddings
            doc.compute_embeddings(self.embedder)

            if doc.text_embedding is not None:
                text_embeddings.append(doc.text_embedding)
            else:
                # Placeholder
                text_embeddings.append(np.zeros(self.embedder.embedding_dim))

            if doc.fused_embedding is not None:
                fused_embeddings.append(doc.fused_embedding)
            else:
                fused_embeddings.append(np.zeros(self.embedder.embedding_dim if self.embedder.embedding_dim else 384))

            if doc.image_embedding is not None:
                image_embeddings[doc.doc_id] = doc.image_embedding

        self.text_embeddings = np.array(text_embeddings) if text_embeddings else None
        self.fused_embeddings = np.array(fused_embeddings) if fused_embeddings else None
        self.image_embeddings = image_embeddings

        if self.text_embeddings is not None:
            print(f"Text embeddings shape: {self.text_embeddings.shape}")
        if self.fused_embeddings is not None:
            print(f"Fused embeddings shape: {self.fused_embeddings.shape}")

    def retrieve_text(self, query: str, k: int = 10) -> list:
        """Retrieve using text embeddings only."""
        if self.text_embeddings is None:
            return []

        query_emb = self.embedder.encode_text(query)
        scores = self.text_embeddings @ query_emb

        top_indices = np.argsort(scores)[::-1][:k]
        results = []
        for idx in top_indices:
            score = scores[idx]
            if score > 0:
                doc_id = self.doc_ids[idx]
                results.append((doc_id, float(score)))

        return results

    def retrieve_fused(self, query: str, k: int = 10) -> list:
        """Retrieve using fused (early fusion) embeddings."""
        if self.fused_embeddings is None:
            return self.retrieve_text(query, k)

        query_emb = self.embedder.encode_text(query)
        # For early fusion, we use text query against fused embeddings
        # In a real system, we'd also encode the query image if available

        # Pad query embedding if needed
        if query_emb.shape[0] < self.fused_embeddings.shape[1] // 2:
            padded = np.zeros(self.fused_embeddings.shape[1])
            padded[:len(query_emb)] = query_emb
            query_emb = padded
        elif query_emb.shape[0] > self.fused_embeddings.shape[1] // 2:
            query_emb = query_emb[:self.fused_embeddings.shape[1] // 2]
            padded = np.zeros(self.fused_embeddings.shape[1])
            padded[:len(query_emb)] = query_emb
            query_emb = padded

        # Use first half of fused embeddings (text part) for text query
        fused_dim = self.fused_embeddings.shape[1]
        query_full = np.zeros(fused_dim)
        query_full[:len(query_emb)] = query_emb

        scores = self.fused_embeddings @ query_full
        top_indices = np.argsort(scores)[::-1][:k]
        results = []
        for idx in top_indices:
            score = scores[idx]
            if score > 0:
                doc_id = self.doc_ids[idx]
                results.append((doc_id, float(score)))

        return results

    def retrieve_late_fusion(self, query: str, k: int = 10,
                              text_weight: float = 0.7,
                              image_weight: float = 0.3) -> list:
        """
        Late fusion: retrieve from both text and image embeddings,
        then combine scores.
        """
        # Text retrieval
        text_results = self.retrieve_text(query, k=len(self.doc_ids))

        # Build score dictionaries
        text_scores = {doc_id: score for doc_id, score in text_results}
        image_scores = {}

        # Image retrieval (if we have image embeddings)
        query_emb = self.embedder.encode_text(query)  # Use text query for image search too
        if self.image_embeddings:
            for doc_id, img_emb in self.image_embeddings.items():
                score = float(np.dot(img_emb, query_emb))
                if score > 0:
                    image_scores[doc_id] = score

        # Combine scores
        all_docs = set(text_scores.keys()) | set(image_scores.keys())
        combined = []
        for doc_id in all_docs:
            t_score = text_scores.get(doc_id, 0.0)
            i_score = image_scores.get(doc_id, 0.0)
            combined_score = text_weight * t_score + image_weight * i_score
            combined.append((doc_id, combined_score))

        combined.sort(key=lambda x: x[1], reverse=True)
        return combined[:k]

    def save(self, filepath: str = None):
        """Save multimodal embeddings."""
        if filepath is None:
            filepath = os.path.join(config.DATA_DIR, "multimodal_embeddings.pkl")

        data = {
            'doc_ids': self.doc_ids,
            'text_embeddings': self.text_embeddings,
            'fused_embeddings': self.fused_embeddings,
            'image_embeddings': self.image_embeddings,
            'embedding_dim': self.embedder.embedding_dim,
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        print(f"Multimodal embeddings saved to {filepath}")

    def load(self, filepath: str = None):
        """Load multimodal embeddings."""
        if filepath is None:
            filepath = os.path.join(config.DATA_DIR, "multimodal_embeddings.pkl")

        with open(filepath, 'rb') as f:
            data = pickle.load(f)

        self.doc_ids = data['doc_ids']
        self.text_embeddings = data['text_embeddings']
        self.fused_embeddings = data['fused_embeddings']
        self.image_embeddings = data.get('image_embeddings', {})
        print(f"Multimodal embeddings loaded from {filepath}")


def create_synthetic_multimodal_documents(num_docs: int = 100,
                                          image_ratio: float = 0.3) -> list:
    """
    Create synthetic multimodal documents for testing when
    the real dataset is unavailable.
    """
    import random
    random.seed(config.RANDOM_SEED)

    financial_texts = [
        "Consolidated statements of cash flows for the fiscal year ended December 31st show significant operating cash flow growth compared to the prior year period.",
        "The quarterly revenue growth and operating margin guidance for the next fiscal quarter indicates a projected increase of 8 to 12 percent year over year.",
        "Net income trends demonstrate consistent growth across all business segments with particular strength in the technology and healthcare divisions.",
        "SEC filing Form 10-K for the annual report includes audited financial statements, management discussion and analysis, and risk factor disclosures.",
        "The indemnification obligations and breach of contract remedies are governed by Delaware general corporation law and the terms of the merger agreement.",
        "Audit committee charter responsibilities include oversight of financial reporting, internal controls, and the appointment of independent auditors.",
        "Force majeure provisions in supply chain agreements provide relief from performance obligations during acts of God, war, and pandemics.",
        "Confidentiality and non-disclosure clauses in the employment agreement protect trade secrets, proprietary information, and customer data.",
        "Total assets of 2.3 billion dollars represent a 15 percent increase from the previous fiscal year, driven by acquisition activity and organic growth.",
        "Liquidity position is supported by 500 million dollars in cash and cash equivalents and available credit facility of 1.2 billion dollars.",
    ]

    legal_texts = [
        "The merger agreement contains standard indemnification provisions and breach of contract remedies including specific performance and monetary damages.",
        "Material adverse effect clauses in the acquisition agreement define conditions that would allow termination of the transaction without penalty.",
        "Intellectual property ownership and licensing terms require all developed technology to be assigned to the acquiring company upon closing.",
        "Non-compete and non-solicitation obligations restrict the seller from competing in the same business for a period of two years post-closing.",
        "Representations and warranties regarding financial statements and tax matters are subject to a standard survival period of 18 months.",
        "The escrow agreement holds back 10 percent of the purchase price to secure potential indemnification claims during the survival period.",
        "Governing law provisions specify that the agreement shall be governed by and construed in accordance with Delaware general corporation law.",
        "Notice provisions require all communications to be in writing and delivered by certified mail or recognized courier service to specified addresses.",
        "Amendment provisions state that no amendment shall be effective unless in writing and signed by both parties to the agreement.",
        "Assignment provisions restrict the transfer of rights and obligations without the prior written consent of the other party to the agreement.",
    ]

    all_texts = financial_texts + legal_texts
    documents = []

    for i in range(num_docs):
        doc_type = "text"
        text = random.choice(all_texts)
        # Add some variation
        text = f"Document {i}: {text}"

        # Determine if this document has an image
        has_image = random.random() < image_ratio

        doc = MultimodalDocument(
            doc_id=f"doc_{i:04d}",
            text=text,
            title=f"Document {i}",
            doc_type=doc_type,
            metadata={"index": i, "has_image": has_image},
        )
        documents.append(doc)

    return documents


if __name__ == "__main__":
    print("Multimodal Module loaded.")
    print("Features: CLIP embeddings, early/late fusion, text+image retrieval")

    # Quick test
    docs = create_synthetic_multimodal_documents(10)
    embedder = MultimodalEmbedder()
    retriever = MultimodalRetriever(embedder)
    retriever.add_documents(docs)

    results = retriever.retrieve_late_fusion(
        "quarterly revenue growth operating margin",
        k=3
    )
    print(f"\nSample retrieval results: {len(results)} documents found")
    for doc_id, score in results:
        print(f"  {doc_id}: {score:.4f}")
