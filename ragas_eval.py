"""
RAGAS evaluation pipeline for the financial RAG system.
Evaluates: Faithfulness, Answer Relevance, Context Recall, Context Precision.
"""

import json
import logging
from dataclasses import dataclass, asdict
from pathlib import Path

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_recall,
    context_precision,
)

from src.generation.rag_chain import FinancialRAGChain

logger = logging.getLogger(__name__)


@dataclass
class EvalResult:
    faithfulness: float
    answer_relevancy: float
    context_recall: float
    context_precision: float
    num_questions: int

    def __str__(self) -> str:
        return (
            f"\n{'='*40}\n"
            f"RAGAS Evaluation Results\n"
            f"{'='*40}\n"
            f"Faithfulness:        {self.faithfulness:.3f}\n"
            f"Answer Relevance:    {self.answer_relevancy:.3f}\n"
            f"Context Recall:      {self.context_recall:.3f}\n"
            f"Context Precision:   {self.context_precision:.3f}\n"
            f"{'='*40}\n"
            f"Evaluated on {self.num_questions} questions\n"
        )


# Sample eval set — extend with domain-specific QA pairs
SAMPLE_EVAL_SET = [
    {
        "question": "What is the primary business of Apple Inc?",
        "ground_truth": "Apple designs, manufactures, and markets smartphones, personal computers, tablets, wearables, and accessories.",
    },
    {
        "question": "What were the main risk factors Apple disclosed?",
        "ground_truth": "Apple disclosed risks including global economic conditions, competition, dependence on key personnel, supply chain disruptions, and regulatory changes.",
    },
    {
        "question": "How does Apple generate most of its revenue?",
        "ground_truth": "Apple generates most of its revenue from iPhone sales, followed by services, Mac, iPad, and wearables.",
    },
    {
        "question": "What is Apple's approach to research and development?",
        "ground_truth": "Apple invests heavily in R&D to develop innovative hardware and software products and services.",
    },
    {
        "question": "What markets does Apple operate in?",
        "ground_truth": "Apple operates in the Americas, Europe, Greater China, Japan, and Rest of Asia Pacific.",
    },
]


class RAGASEvaluator:
    """
    Runs RAGAS evaluation metrics on the financial RAG system.

    RAGAS Metrics:
        faithfulness      — Are answers grounded in retrieved context?
        answer_relevancy  — Are answers relevant to the question?
        context_recall    — Does retrieved context cover the ground truth?
        context_precision — Is the retrieved context precise and focused?
    """

    def __init__(self, chain: FinancialRAGChain):
        self.chain = chain

    def build_eval_dataset(
        self, eval_set: list[dict]
    ) -> Dataset:
        """Run RAG over eval questions and collect inputs/outputs for RAGAS."""
        questions = []
        answers = []
        contexts = []
        ground_truths = []

        for item in eval_set:
            question = item["question"]
            ground_truth = item["ground_truth"]

            logger.info(f"Running RAG for: {question[:60]}...")
            response = self.chain.query(question)

            questions.append(question)
            answers.append(response.answer)
            contexts.append([src.text for src in response.sources])
            ground_truths.append(ground_truth)

        return Dataset.from_dict({
            "question": questions,
            "answer": answers,
            "contexts": contexts,
            "ground_truth": ground_truths,
        })

    def evaluate(
        self,
        eval_set: list[dict] | None = None,
        save_path: str | None = None,
    ) -> EvalResult:
        """
        Run full RAGAS evaluation.

        Args:
            eval_set: List of {"question": ..., "ground_truth": ...} dicts.
                      Defaults to SAMPLE_EVAL_SET if None.
            save_path: Optional path to save results as JSON.

        Returns:
            EvalResult dataclass with all metric scores.
        """
        eval_set = eval_set or SAMPLE_EVAL_SET
        logger.info(f"Evaluating on {len(eval_set)} questions...")

        dataset = self.build_eval_dataset(eval_set)

        result = evaluate(
            dataset,
            metrics=[
                faithfulness,
                answer_relevancy,
                context_recall,
                context_precision,
            ],
        )

        eval_result = EvalResult(
            faithfulness=result["faithfulness"],
            answer_relevancy=result["answer_relevancy"],
            context_recall=result["context_recall"],
            context_precision=result["context_precision"],
            num_questions=len(eval_set),
        )

        print(eval_result)

        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            with open(save_path, "w") as f:
                json.dump(asdict(eval_result), f, indent=2)
            logger.info(f"Results saved to {save_path}")

        return eval_result


if __name__ == "__main__":
    from src.generation.rag_chain import build_chain

    chain = build_chain()
    evaluator = RAGASEvaluator(chain)
    evaluator.evaluate(save_path="data/eval_results.json")
