"""Evaluation harness for the RAG pipeline.

Measures the two things that matter in production RAG:

1. Retrieval quality — hit rate & MRR: for each eval question, did the
   expected source document appear in the retrieved chunks, and how high?
2. Answer faithfulness — LLM-as-judge: is every claim in the answer
   supported by the retrieved context? (scored 1-5 by the LLM)

Eval set format (JSONL), one object per line:
    {"question": "...", "expected_source": "rag_overview.md"}

Run:  python -m app.evaluation.harness data/eval_questions.jsonl
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

from app.generation.llm import complete
from app.generation.pipeline import answer_query
from app.retrieval.retriever import retrieve

JUDGE_SYSTEM = """You are grading a RAG system's answer for faithfulness.
Given the context passages and the answer, score how well the answer is
supported by the context on a 1-5 scale:
5 = fully supported, 3 = partially supported, 1 = contradicts or invents facts.
Respond with ONLY the integer score."""


def _judge_faithfulness(context: str, answer: str) -> int:
    raw = complete(
        system=JUDGE_SYSTEM,
        user_message=f"Context:\n{context}\n\nAnswer:\n{answer}\n\nScore (1-5):",
    ).strip()
    try:
        return max(1, min(5, int(raw[:1])))
    except ValueError:
        return 0  # judge failed to produce a score


def evaluate(eval_path: Path) -> dict:
    cases = [json.loads(line) for line in eval_path.read_text().splitlines() if line.strip()]

    hits, reciprocal_ranks, faithfulness_scores = [], [], []

    for case in cases:
        question, expected = case["question"], case.get("expected_source")

        chunks = retrieve(question)
        sources = [c["source"] for c in chunks]

        if expected:
            hit = expected in sources
            hits.append(hit)
            reciprocal_ranks.append(1.0 / (sources.index(expected) + 1) if hit else 0.0)

        result = answer_query(question)
        context = "\n\n".join(c["text"] for c in result.sources)
        score = _judge_faithfulness(context, result.answer)
        faithfulness_scores.append(score)

        print(f"Q: {question[:70]}")
        print(f"   retrieved={sources}  faithfulness={score}/5\n")

    report = {
        "cases": len(cases),
        "retrieval_hit_rate": round(sum(hits) / len(hits), 3) if hits else None,
        "mrr": round(statistics.mean(reciprocal_ranks), 3) if reciprocal_ranks else None,
        "mean_faithfulness": round(statistics.mean(faithfulness_scores), 2)
        if faithfulness_scores
        else None,
    }
    print("=" * 50)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/eval_questions.jsonl")
    evaluate(path)
