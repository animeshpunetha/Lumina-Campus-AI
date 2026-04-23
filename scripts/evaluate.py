import json
import time
from pathlib import Path

from app.services.rag_service import RAGService


def main() -> None:
    dataset = Path("data/ground_truth.json")
    if not dataset.exists():
        raise FileNotFoundError("data/ground_truth.json not found")

    with dataset.open("r", encoding="utf-8") as f:
        cases = json.load(f)

    service = RAGService()
    results = []

    for case in cases:
        start = time.perf_counter()
        out = service.answer_question(case["query"])
        elapsed_ms = (time.perf_counter() - start) * 1000
        results.append(
            {
                "query": case["query"],
                "expected": case["expected_answer"],
                "actual": out["answer"],
                "source": out["source"],
                "score": out.get("score"),
                "latency_ms": round(elapsed_ms, 2),
            }
        )

    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
