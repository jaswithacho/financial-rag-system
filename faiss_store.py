"""
FAISS vector store for dense semantic retrieval.
"""

import logging
import pickle
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.ingestion.chunker import Chunk
from src.retrieval.hybrid_retriever import RetrievedChunk

logger = logging.getLogger(__name__)


class FAISSStore:
    """
    Wraps FAISS IndexFlatIP for cosine similarity search over chunk embeddings.
    Uses Inner Product on normalized vectors = cosine similarity.
    """

    def __init__(
        self,
        embedding_model: str = "BAAI/bge-large-en-v1.5",
        embedding_dim: int = 1024,
        index_path: str = "data/faiss_index",
    ):
        self.embedding_model_name = embedding_model
        self.embedding_dim = embedding_dim
        self.index_path = Path(index_path)
        self.index_path.mkdir(parents=True, exist_ok=True)

        self.embedder = SentenceTransformer(embedding_model)
        self.index = faiss.IndexFlatIP(embedding_dim)
        self.chunks: list[Chunk] = []

    def add_chunks(self, chunks: list[Chunk], batch_size: int = 64) -> None:
        """Embed and add chunks to FAISS index."""
        logger.info(f"Embedding {len(chunks)} chunks...")

        texts = [c.text for c in chunks]
        embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            batch_emb = self.embedder.encode(
                batch,
                normalize_embeddings=True,
                show_progress_bar=True,
            )
            embeddings.append(batch_emb)
            logger.info(f"Embedded {min(i + batch_size, len(texts))}/{len(texts)}")

        all_embeddings = np.vstack(embeddings).astype("float32")
        self.index.add(all_embeddings)
        self.chunks.extend(chunks)

        logger.info(f"FAISS index now has {self.index.ntotal} vectors")

    def search(self, query_embedding: np.ndarray, k: int = 20) -> list[RetrievedChunk]:
        """Search FAISS index for nearest neighbors."""
        if self.index.ntotal == 0:
            logger.warning("FAISS index is empty")
            return []

        query_vec = np.array([query_embedding]).astype("float32")
        scores, indices = self.index.search(query_vec, min(k, self.index.ntotal))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            chunk = self.chunks[idx]
            results.append(RetrievedChunk(
                text=chunk.text,
                metadata=chunk.metadata,
                score=float(score),
                source="faiss",
            ))

        return results

    def save(self) -> None:
        """Persist index and chunk metadata to disk."""
        faiss.write_index(self.index, str(self.index_path / "index.faiss"))
        with open(self.index_path / "chunks.pkl", "wb") as f:
            pickle.dump(self.chunks, f)
        logger.info(f"Saved FAISS index to {self.index_path}")

    def load(self) -> None:
        """Load index and chunk metadata from disk."""
        index_file = self.index_path / "index.faiss"
        chunks_file = self.index_path / "chunks.pkl"

        if not index_file.exists():
            raise FileNotFoundError(f"No FAISS index found at {index_file}")

        self.index = faiss.read_index(str(index_file))
        with open(chunks_file, "rb") as f:
            self.chunks = pickle.load(f)

        logger.info(f"Loaded FAISS index with {self.index.ntotal} vectors")
