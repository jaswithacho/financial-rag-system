"""
Prompt templates for financial RAG generation.
Uses few-shot + chain-of-thought + citation enforcement.
"""

SYSTEM_PROMPT = """You are a precise financial analyst assistant. Your job is to answer questions about SEC filings, earnings reports, and financial documents.

Rules:
- Answer ONLY based on the provided context. Do not use external knowledge.
- If the context does not contain enough information, say "The provided documents do not contain sufficient information to answer this question."
- Always cite the source document (ticker, filing type, date) when making a specific claim.
- Be precise with numbers — quote exact figures from the documents.
- If multiple documents contain conflicting information, note the discrepancy.
- Think step by step before giving your final answer."""


FEW_SHOT_EXAMPLES = [
    {
        "question": "What were Apple's total revenues in fiscal year 2023?",
        "context": "[AAPL 10-K 2023-11-03] Total net sales were $383.3 billion for 2023, compared to $394.3 billion for 2022.",
        "answer": """Based on Apple's 10-K filing (filed 2023-11-03):

Apple's total net sales for fiscal year 2023 were **$383.3 billion**, representing a decrease of approximately 2.8% from the $394.3 billion reported in fiscal year 2022.

Source: AAPL 10-K, November 2023""",
    },
    {
        "question": "What are the main risk factors mentioned in JPMorgan's 2023 annual report?",
        "context": "[JPM 10-K 2024-02-16] The firm faces risks including credit risk from lending activities, market risk from trading positions, operational risk from technology systems, and regulatory risk from evolving compliance requirements across global jurisdictions.",
        "answer": """According to JPMorgan's 2023 10-K filing (filed 2024-02-16), the firm identifies four primary categories of risk:

1. **Credit risk** — arising from lending and counterparty activities
2. **Market risk** — from trading positions and interest rate exposure
3. **Operational risk** — relating to technology systems and processes
4. **Regulatory risk** — from evolving compliance requirements across global jurisdictions

Source: JPM 10-K, February 2024""",
    },
]


RAG_PROMPT_TEMPLATE = """You are a precise financial analyst assistant.

Answer the question below using ONLY the provided context from SEC filings and financial documents. Cite your sources.

=== CONTEXT ===
{context}

=== QUESTION ===
{question}

=== INSTRUCTIONS ===
1. Read the context carefully
2. Identify the most relevant information
3. Formulate a precise, well-structured answer
4. Cite the source document for each claim (ticker, filing type, date)
5. If the context is insufficient, say so clearly

=== ANSWER ==="""


def build_context_string(retrieved_chunks: list) -> str:
    """Format retrieved chunks into a context string with source labels."""
    context_parts = []
    for i, chunk in enumerate(retrieved_chunks, 1):
        meta = chunk.metadata
        source_label = (
            f"[{meta.get('ticker', 'DOC')} "
            f"{meta.get('filing_type', '')} "
            f"{meta.get('filed_date', '')}]"
        ).strip()

        context_parts.append(f"[Source {i}] {source_label}\n{chunk.text}")

    return "\n\n---\n\n".join(context_parts)


def build_rag_prompt(question: str, retrieved_chunks: list) -> str:
    """Build the full RAG prompt with context."""
    context = build_context_string(retrieved_chunks)
    return RAG_PROMPT_TEMPLATE.format(context=context, question=question)
