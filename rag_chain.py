"""
End-to-end RAG chain for financial document Q&A.
"""

import logging
import os
from dataclasses import dataclass

from openai import OpenAI

from src.retrieval.hybrid_retriever import HybridRetriever, RetrievedChunk
from src.generation.prompt_templates import (
    SYSTEM_PROMPT,
    build_rag_prompt,
    build_context_string,
)

logger = logging.getLogger(__name__)


@dataclass
class RAGResponse:
    question: str
    answer: str
    sources: list[RetrievedChunk]
    context_used: str
    model: str
    tokens_used: int


class FinancialRAGChain:
    """
    Orchestrates the full RAG pipeline:
      Query → Hybrid Retrieval → Prompt → GPT-4-turbo → Grounded Answer

    Usage:
        chain = FinancialRAGChain(retriever=retriever)
        response = chain.query("What were Apple's revenues in 2023?")
        print(response.answer)
    """

    def __init__(
        self,
        retriever: HybridRetriever,
        model: str = "gpt-4-turbo",
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ):
        self.retriever = retriever
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    def query(self, question: str, top_k: int = 5) -> RAGResponse:
        """
        Run the full RAG pipeline for a question.

        Args:
            question: Natural language question about financial documents
            top_k: Number of chunks to retrieve and include in context

        Returns:
            RAGResponse with answer, sources, and metadata
        """
        logger.info(f"Processing query: '{question[:80]}...'")

        # 1. Retrieve relevant chunks
        retrieved = self.retriever.retrieve(question)
        sources = retrieved[:top_k]

        if not sources:
            return RAGResponse(
                question=question,
                answer="No relevant documents found. Please ensure documents have been ingested.",
                sources=[],
                context_used="",
                model=self.model,
                tokens_used=0,
            )

        # 2. Build prompt with context
        prompt = build_rag_prompt(question, sources)
        context_str = build_context_string(sources)

        logger.info(f"Built prompt with {len(sources)} source chunks")

        # 3. Generate answer
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )

        answer = response.choices[0].message.content
        tokens_used = response.usage.total_tokens

        logger.info(f"Generated answer ({tokens_used} tokens)")

        return RAGResponse(
            question=question,
            answer=answer,
            sources=sources,
            context_used=context_str,
            model=self.model,
            tokens_used=tokens_used,
        )

    def batch_query(self, questions: list[str]) -> list[RAGResponse]:
        """Run multiple queries sequentially."""
        return [self.query(q) for q in questions]


def build_chain(index_path: str = "data") -> FinancialRAGChain:
    """
    Factory function to build a ready-to-use RAG chain from saved indexes.

    Usage:
        chain = build_chain()
        response = chain.query("What is Apple's revenue?")
    """
    from src.retrieval.faiss_store import FAISSStore
    from src.retrieval.bm25_store import BM25Store

    faiss_store = FAISSStore(index_path=f"{index_path}/faiss_index")
    faiss_store.load()

    bm25_store = BM25Store(index_path=f"{index_path}/bm25_index")
    bm25_store.load()

    retriever = HybridRetriever(
        faiss_store=faiss_store,
        bm25_store=bm25_store,
    )

    return FinancialRAGChain(retriever=retriever)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True, help="Question to ask")
    parser.add_argument("--index-path", default="data", help="Path to saved indexes")
    args = parser.parse_args()

    chain = build_chain(args.index_path)
    response = chain.query(args.query)

    print(f"\n{'='*60}")
    print(f"Q: {response.question}")
    print(f"{'='*60}")
    print(f"A: {response.answer}")
    print(f"\n--- Sources ({len(response.sources)}) ---")
    for i, src in enumerate(response.sources, 1):
        meta = src.metadata
        print(f"[{i}] {meta.get('ticker')} {meta.get('filing_type')} {meta.get('filed_date')} (score: {src.score:.3f})")
    print(f"\nTokens used: {response.tokens_used}")
