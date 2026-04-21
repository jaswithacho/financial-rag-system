"""
Hybrid retriever combining FAISS dense search and BM25 sparse retrieval.
Uses Reciprocal Rank Fusion (RRF) and cross-encoder reranking.
"""

import logging
from dataclasses import dataclass

import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    text: str
    metadata: dict
    score: float
    source: str  # "faiss", "bm25", or "hybrid"


class HybridRetriever:
    """
    Retrieves relevant chunks via:
      1. FAISS dense vector search (semantic similarity)
      2. BM25 sparse keyword search
      3. Reciprocal Rank Fusion to merge results
      4. Cross-encoder reranking for final top-k

    This combination consistently outperforms either method alone,
    especially for financial text where both terminology (BM25)
    and semantics (FAISS) matter.
    """

    def __init__(
        self,
        faiss_store,
        bm25_store,
        embedding_model: str = "BAAI/bge-large-en-v1.5",
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        top_k_retrieval: int = 20,
        top_k_rerank: int = 5,
        rrf_k: int = 60,
        faiss_weight: float = 0.6,
        bm25_weight: float = 0.4,
    ):
        self.faiss_store = faiss_store
        self.bm25_store = bm25_store
        self.top_k_retrieval = top_k_retrieval
        self.top_k_rerank = top_k_rerank
        self.rrf_k = rrf_k
        self.faiss_weight = faiss_weight
        self.bm25_weight = bm25_weight

        logger.info(f"Loading embedding model: {embedding_model}")
        self.embedder = SentenceTransformer(embedding_model)

        logger.info(f"Loading reranker: {reranker_model}")
        self.reranker = CrossEncoder(reranker_model, max_length=512)

    def _reciprocal_rank_fusion(
        self,
        faiss_results: list[RetrievedChunk],
        bm25_results: list[RetrievedChunk],
    ) -> list[tuple[str, float, RetrievedChunk]]:
        """
        Combine FAISS and BM25 results using Reciprocal Rank Fusion.
        RRF score = Σ weight_i / (k + rank_i)
        """
        scores: dict[str, float] = {}
        chunks: dict[str, RetrievedChunk] = {}

        for rank, chunk in enumerate(faiss_results):
            key = chunk.text[:100]  # use text prefix as dedup key
            scores[key] = scores.get(key, 0) + self.faiss_weight / (self.rrf_k + rank + 1)
            chunks[key] = chunk

        for rank, chunk in enumerate(bm25_results):
            key = chunk.text[:100]
            scores[key] = scores.get(key, 0) + self.bm25_weight / (self.rrf_k + rank + 1)
            if key not in chunks:
                chunks[key] = chunk

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [(key, score, chunks[key]) for key, score in ranked]

    def _rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        """Cross-encoder reranking for precision over top candidates."""
        if not candidates:
            return []

        pairs = [(query, c.text) for c in candidates]
        scores = self.reranker.predict(pairs)

        reranked = sorted(
            zip(candidates, scores),
            key=lambda x: x[1],
            reverse=True,
        )

        results = []
        for chunk, score in reranked[: self.top_k_rerank]:
            chunk.score = float(score)
            chunk.source = "reranked"
            results.append(chunk)

        return results

    def retrieve(self, query: str, use_reranker: bool = True) -> list[RetrievedChunk]:
        """
        Full retrieval pipeline for a query.

        Args:
            query: Natural language question
            use_reranker: Whether to apply cross-encoder reranking

        Returns:
            List of top-k RetrievedChunk objects, ranked by relevance
        """
        logger.info(f"Retrieving for query: '{query[:80]}...'")

        # 1. Embed query
        query_embedding = self.embedder.encode(query, normalize_embeddings=True)

        # 2. FAISS dense retrieval
        faiss_results = self.faiss_store.search(
            query_embedding, k=self.top_k_retrieval
        )
        logger.info(f"FAISS returned {len(faiss_results)} results")

        # 3. BM25 sparse retrieval
        bm25_results = self.bm25_store.search(query, k=self.top_k_retrieval)
        logger.info(f"BM25 returned {len(bm25_results)} results")

        # 4. Reciprocal Rank Fusion
        fused = self._reciprocal_rank_fusion(faiss_results, bm25_results)
        candidates = [chunk for _, _, chunk in fused[: self.top_k_retrieval]]

        # 5. Rerank
        if use_reranker:
            results = self._rerank(query, candidates)
            logger.info(f"Reranker returned top {len(results)} chunks")
        else:
            results = candidates[: self.top_k_rerank]

        return results

    def retrieve_batch(self, queries: list[str]) -> list[list[RetrievedChunk]]:
        """Retrieve for multiple queries."""
        return [self.retrieve(q) for q in queries]
