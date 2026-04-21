"""
Tests for the hybrid retrieval system.
"""

import pytest
from unittest.mock import MagicMock, patch
import numpy as np

from src.ingestion.chunker import FinancialChunker, Chunk
from src.retrieval.hybrid_retriever import HybridRetriever, RetrievedChunk


# --- Chunker tests ---

class TestFinancialChunker:

    def test_fixed_chunk_basic(self):
        chunker = FinancialChunker(strategy="fixed", chunk_size=50)
        text = "This is a test. " * 100
        chunks = chunker.chunk(text, metadata={"doc_id": "test"})
        assert len(chunks) > 1
        assert all(isinstance(c, Chunk) for c in chunks)

    def test_section_chunk_with_headers(self):
        chunker = FinancialChunker(strategy="section")
        text = """
Item 1. Business Overview
Apple Inc. designs and sells smartphones.

Item 1A. Risk Factors
The company faces competitive risks from many players.

Item 7. Management Discussion
Revenue grew 5% year over year.
        """
        chunks = chunker.chunk(text, metadata={"ticker": "AAPL"})
        assert len(chunks) >= 3
        assert any("section" in c.metadata for c in chunks)

    def test_chunk_metadata_preserved(self):
        chunker = FinancialChunker(strategy="fixed", chunk_size=50)
        meta = {"ticker": "AAPL", "filing_type": "10-K", "filed_date": "2023-11-03"}
        chunks = chunker.chunk("Some text. " * 20, metadata=meta)
        for chunk in chunks:
            assert chunk.metadata["ticker"] == "AAPL"

    def test_empty_text(self):
        chunker = FinancialChunker()
        chunks = chunker.chunk("", metadata={})
        assert chunks == []

    def test_chunk_documents(self):
        chunker = FinancialChunker(strategy="fixed", chunk_size=30)
        docs = [
            {"text": "Apple revenue was $383B. " * 10, "metadata": {"ticker": "AAPL"}},
            {"text": "Microsoft revenue was $211B. " * 10, "metadata": {"ticker": "MSFT"}},
        ]
        chunks = chunker.chunk_documents(docs)
        assert len(chunks) > 2
        tickers = {c.metadata.get("ticker") for c in chunks}
        assert "AAPL" in tickers
        assert "MSFT" in tickers


# --- Hybrid retriever tests ---

class TestHybridRetriever:

    def _make_mock_chunk(self, text: str, score: float = 0.9) -> RetrievedChunk:
        return RetrievedChunk(
            text=text,
            metadata={"ticker": "AAPL", "filing_type": "10-K"},
            score=score,
            source="faiss",
        )

    def test_rrf_merges_results(self):
        faiss_store = MagicMock()
        bm25_store = MagicMock()

        retriever = HybridRetriever.__new__(HybridRetriever)
        retriever.rrf_k = 60
        retriever.faiss_weight = 0.6
        retriever.bm25_weight = 0.4
        retriever.top_k_retrieval = 10
        retriever.top_k_rerank = 3

        faiss_results = [self._make_mock_chunk(f"chunk {i}") for i in range(5)]
        bm25_results = [self._make_mock_chunk(f"bm25 chunk {i}") for i in range(5)]

        fused = retriever._reciprocal_rank_fusion(faiss_results, bm25_results)
        assert len(fused) <= 10
        assert all(score > 0 for _, score, _ in fused)

    def test_rrf_boosts_overlap(self):
        """Chunks appearing in both FAISS and BM25 should score higher."""
        retriever = HybridRetriever.__new__(HybridRetriever)
        retriever.rrf_k = 60
        retriever.faiss_weight = 0.6
        retriever.bm25_weight = 0.4

        shared_text = "shared chunk text"
        shared = RetrievedChunk(text=shared_text, metadata={}, score=0.9, source="faiss")
        unique = RetrievedChunk(text="unique faiss chunk", metadata={}, score=0.8, source="faiss")

        faiss_results = [shared, unique]
        bm25_results = [
            RetrievedChunk(text=shared_text, metadata={}, score=0.85, source="bm25"),
        ]

        fused = retriever._reciprocal_rank_fusion(faiss_results, bm25_results)
        scores = {key: score for key, score, _ in fused}

        shared_key = shared_text[:100]
        unique_key = "unique faiss chunk"[:100]
        assert scores[shared_key] > scores[unique_key]
