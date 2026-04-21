"""
Semantic chunking strategies for financial documents.
Supports fixed-size, sentence-boundary, and section-aware chunking.
"""

import re
from dataclasses import dataclass, field
from typing import Literal

from langchain.text_splitter import RecursiveCharacterTextSplitter


@dataclass
class Chunk:
    text: str
    metadata: dict = field(default_factory=dict)
    chunk_id: str = ""
    token_count: int = 0


ChunkStrategy = Literal["fixed", "sentence", "section"]


# SEC filing section headers to split on
SEC_SECTION_HEADERS = [
    r"Item\s+1[^A-Z]",       # Item 1. Business
    r"Item\s+1A",             # Item 1A. Risk Factors
    r"Item\s+1B",
    r"Item\s+2\.",
    r"Item\s+3\.",
    r"Item\s+7[^A-Z]",       # Item 7. MD&A
    r"Item\s+7A",
    r"Item\s+8\.",
    r"MANAGEMENT'S DISCUSSION",
    r"RISK FACTORS",
    r"QUANTITATIVE AND QUALITATIVE",
    r"FINANCIAL STATEMENTS",
    r"NOTES TO FINANCIAL",
]


class FinancialChunker:
    """
    Chunks financial documents with awareness of SEC filing structure.

    Strategies:
        fixed    — Fixed token windows with overlap (baseline)
        sentence — Split on sentence boundaries, respect paragraph structure
        section  — Split on SEC Item headers first, then recursively chunk

    The 'section' strategy tends to produce highest retrieval precision
    as chunks stay within semantic sections (Risk Factors, MD&A, etc.)
    """

    def __init__(
        self,
        strategy: ChunkStrategy = "section",
        chunk_size: int = 512,
        chunk_overlap: int = 64,
    ):
        self.strategy = strategy
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk(self, text: str, metadata: dict | None = None) -> list[Chunk]:
        metadata = metadata or {}

        if self.strategy == "fixed":
            return self._fixed_chunk(text, metadata)
        elif self.strategy == "sentence":
            return self._sentence_chunk(text, metadata)
        elif self.strategy == "section":
            return self._section_chunk(text, metadata)
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

    def _fixed_chunk(self, text: str, metadata: dict) -> list[Chunk]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        texts = splitter.split_text(text)
        return [
            Chunk(
                text=t,
                metadata={**metadata, "strategy": "fixed"},
                chunk_id=f"{metadata.get('doc_id', 'doc')}_{i}",
                token_count=len(t.split()),
            )
            for i, t in enumerate(texts)
        ]

    def _sentence_chunk(self, text: str, metadata: dict) -> list[Chunk]:
        # Split into paragraphs first
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

        chunks = []
        current = []
        current_len = 0
        chunk_idx = 0

        for para in paragraphs:
            para_len = len(para.split())
            if current_len + para_len > self.chunk_size and current:
                chunk_text = "\n\n".join(current)
                chunks.append(Chunk(
                    text=chunk_text,
                    metadata={**metadata, "strategy": "sentence"},
                    chunk_id=f"{metadata.get('doc_id', 'doc')}_{chunk_idx}",
                    token_count=len(chunk_text.split()),
                ))
                chunk_idx += 1
                # Overlap: keep last paragraph
                current = current[-1:] if self.chunk_overlap > 0 else []
                current_len = len(current[0].split()) if current else 0

            current.append(para)
            current_len += para_len

        if current:
            chunk_text = "\n\n".join(current)
            chunks.append(Chunk(
                text=chunk_text,
                metadata={**metadata, "strategy": "sentence"},
                chunk_id=f"{metadata.get('doc_id', 'doc')}_{chunk_idx}",
                token_count=len(chunk_text.split()),
            ))

        return chunks

    def _section_chunk(self, text: str, metadata: dict) -> list[Chunk]:
        """Split on SEC Item headers, then recursively chunk each section."""
        combined_pattern = "|".join(SEC_SECTION_HEADERS)
        section_regex = re.compile(combined_pattern, re.IGNORECASE | re.MULTILINE)

        # Find all section boundaries
        boundaries = [m.start() for m in section_regex.finditer(text)]
        boundaries.append(len(text))

        if len(boundaries) <= 1:
            # No section headers found, fall back to sentence chunking
            return self._sentence_chunk(text, metadata)

        sections = []
        for i in range(len(boundaries) - 1):
            section_text = text[boundaries[i]:boundaries[i + 1]].strip()
            if section_text:
                sections.append(section_text)

        # Recursively chunk each section with sentence strategy
        all_chunks = []
        for section_idx, section in enumerate(sections):
            section_header = section.split("\n")[0][:60]
            section_meta = {
                **metadata,
                "section": section_header,
                "section_idx": section_idx,
                "strategy": "section",
            }
            sub_chunks = self._sentence_chunk(section, section_meta)
            all_chunks.extend(sub_chunks)

        return all_chunks

    def chunk_documents(self, documents: list[dict]) -> list[Chunk]:
        """
        Chunk a list of documents.

        Each document should have 'text' and optionally 'metadata' keys.
        """
        all_chunks = []
        for doc in documents:
            text = doc.get("text", "")
            metadata = doc.get("metadata", {})
            chunks = self.chunk(text, metadata)
            all_chunks.extend(chunks)

        return all_chunks
