"""
BM25 sparse retrieval store for keyword-based search.
"""

import logging
import pickle
from pathlib import Path

from rank_bm25 import BM25Okapi

from src.ingestion.chunker import Chunk
from src.retrieval.hybrid_retriever import RetrievedChunk

logger = logging.getLogger(__name__)


def tokenize(text: str) -> list[str]:
    """Simple whitespace + lowercase tokenizer."""
    return text.lower().split()


class BM25Store:
    """
    BM25 sparse retrieval over chunked financial documents.
    Complements FAISS by catching exact keyword/ticker matches
    that semantic search misses.
    """

    def __init__(self, index_path: str = "data/bm25_index"):
        self.index_path = Path(index_path)
        self.index_path.mkdir(parents=True, exist_ok=True)
        self.bm25 = None
        self.chunks: list[Chunk] = []

    def add_chunks(self, chunks: list[Chunk]) -> None:
        """Build BM25 index from chunks."""
        logger.info(f"Building BM25 index over {len(chunks)} chunks...")
        self.chunks = chunks
        tokenized = [tokenize(c.text) for c in chunks]
        self.bm25 = BM25Okapi(tokenized)
        logger.info("BM25 index built")

    def search(self, query: str, k: int = 20) -> list[RetrievedChunk]:
        """BM25 search for top-k chunks."""
        if self.bm25 is None:
            logger.warning("BM25 index not built yet")
            return []

        tokenized_query = tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)

        top_indices = scores.argsort()[::-1][:k]

        results = []
        for idx in top_indices:
            if scores[idx] == 0:
                continue
            chunk = self.chunks[idx]
            results.append(RetrievedChunk(
                text=chunk.text,
                metadata=chunk.metadata,
                score=float(scores[idx]),
                source="bm25",
            ))

        return results

    def save(self) -> None:
        with open(self.index_path / "bm25.pkl", "wb") as f:
            pickle.dump({"bm25": self.bm25, "chunks": self.chunks}, f)
        logger.info(f"Saved BM25 index to {self.index_path}")

    def load(self) -> None:
        bm25_file = self.index_path / "bm25.pkl"
        if not bm25_file.exists():
            raise FileNotFoundError(f"No BM25 index found at {bm25_file}")
        with open(bm25_file, "rb") as f:
            data = pickle.load(f)
        self.bm25 = data["bm25"]
        self.chunks = data["chunks"]
        logger.info(f"Loaded BM25 index with {len(self.chunks)} chunks")
