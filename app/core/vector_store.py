"""ChromaDB vector store wrapper with graceful degradation."""

import logging
from typing import List, Dict, Optional, Any
import hashlib

logger = logging.getLogger(__name__)


class VectorStore:
    """
    Wrapper around ChromaDB for storing and querying content embeddings.

    Gracefully degrades if ChromaDB or sentence-transformers are unavailable.
    """

    def __init__(
        self,
        persist_dir: str = "./chroma_data",
        collection_name: str = "seo_content",
        embedding_model: str = "all-MiniLM-L6-v2",
        enabled: bool = True,
    ):
        self._persist_dir = persist_dir
        self._collection_name = collection_name
        self._embedding_model_name = embedding_model
        self._enabled = enabled
        self._client = None
        self._collection = None
        self._embedding_model = None
        self._available = False
        self._embeddings_available = False

        if self._enabled:
            self._initialize()

    def _initialize(self):
        """Attempt to initialize ChromaDB and embedding model."""
        # Initialize ChromaDB
        try:
            import chromadb
            self._client = chromadb.Client()
            self._collection = self._client.get_or_create_collection(
                name=self._collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            self._available = True
            logger.info("ChromaDB initialized successfully")
        except Exception as e:
            logger.warning(f"ChromaDB not available: {e}. Semantic storage disabled.")
            self._available = False

        # Initialize embedding model
        try:
            from sentence_transformers import SentenceTransformer
            self._embedding_model = SentenceTransformer(self._embedding_model_name)
            self._embeddings_available = True
            logger.info(f"Embedding model '{self._embedding_model_name}' loaded")
        except Exception as e:
            logger.warning(f"Sentence-transformers not available: {e}. Embeddings disabled.")
            self._embeddings_available = False

    @property
    def is_available(self) -> bool:
        """Whether the vector store is operational."""
        return self._available

    @property
    def embeddings_available(self) -> bool:
        """Whether embedding generation is available."""
        return self._embeddings_available

    def generate_embeddings(self, texts: List[str]) -> Optional[List[List[float]]]:
        """
        Generate embeddings for a list of texts.

        Returns None if embeddings are not available.
        """
        if not self._embeddings_available or not self._embedding_model:
            return None
        try:
            embeddings = self._embedding_model.encode(texts, show_progress_bar=False)
            return [emb.tolist() for emb in embeddings]
        except Exception as e:
            logger.error(f"Embedding generation failed: {e}")
            return None

    def add_content(
        self,
        content_id: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        Add content to the vector store.

        Returns True if successfully added, False otherwise.
        """
        if not self._available:
            return False

        try:
            doc_metadata = metadata or {}
            # ChromaDB metadata values must be str, int, float, or bool
            safe_metadata = {}
            for k, v in doc_metadata.items():
                if isinstance(v, (str, int, float, bool)):
                    safe_metadata[k] = v
                else:
                    safe_metadata[k] = str(v)

            if self._embeddings_available:
                embeddings = self.generate_embeddings([content])
                if embeddings:
                    self._collection.upsert(
                        ids=[content_id],
                        documents=[content],
                        embeddings=embeddings,
                        metadatas=[safe_metadata],
                    )
                    return True

            # Fall back to letting ChromaDB handle embeddings
            self._collection.upsert(
                ids=[content_id],
                documents=[content],
                metadatas=[safe_metadata],
            )
            return True
        except Exception as e:
            logger.error(f"Failed to add content to vector store: {e}")
            return False

    def query_similar(
        self,
        query_text: str,
        n_results: int = 5,
    ) -> List[Dict]:
        """
        Query the vector store for content similar to the query text.

        Returns a list of dicts with content_snippet, similarity_score, source_id.
        """
        if not self._available:
            return []

        try:
            if self._embeddings_available:
                query_embedding = self.generate_embeddings([query_text])
                if query_embedding:
                    results = self._collection.query(
                        query_embeddings=query_embedding,
                        n_results=n_results,
                    )
                else:
                    results = self._collection.query(
                        query_texts=[query_text],
                        n_results=n_results,
                    )
            else:
                results = self._collection.query(
                    query_texts=[query_text],
                    n_results=n_results,
                )

            similar = []
            if results and results["ids"] and results["ids"][0]:
                documents = results["documents"][0] if results["documents"] else []
                distances = results["distances"][0] if results["distances"] else []
                ids = results["ids"][0]

                for i, doc_id in enumerate(ids):
                    snippet = documents[i][:300] if i < len(documents) else ""
                    # ChromaDB returns distances; convert to similarity
                    distance = distances[i] if i < len(distances) else 1.0
                    similarity = max(0, 1.0 - distance)
                    similar.append({
                        "content_snippet": snippet,
                        "similarity_score": round(similarity, 4),
                        "source_id": doc_id,
                    })

            return similar
        except Exception as e:
            logger.error(f"Vector store query failed: {e}")
            return []

    def compute_similarity(self, text1: str, text2: str) -> float:
        """
        Compute cosine similarity between two texts using embeddings.

        Returns 0.0 if embeddings are not available.
        """
        if not self._embeddings_available:
            return 0.0

        try:
            embeddings = self.generate_embeddings([text1, text2])
            if embeddings and len(embeddings) == 2:
                import numpy as np
                vec1 = np.array(embeddings[0])
                vec2 = np.array(embeddings[1])
                cosine_sim = float(
                    np.dot(vec1, vec2)
                    / (np.linalg.norm(vec1) * np.linalg.norm(vec2) + 1e-10)
                )
                return round(cosine_sim, 4)
        except Exception as e:
            logger.error(f"Similarity computation failed: {e}")
        return 0.0

    def generate_content_id(self, content: str) -> str:
        """Generate a deterministic ID for content based on its hash."""
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def get_collection_count(self) -> int:
        """Return the number of items in the collection."""
        if not self._available:
            return 0
        try:
            return self._collection.count()
        except Exception:
            return 0
