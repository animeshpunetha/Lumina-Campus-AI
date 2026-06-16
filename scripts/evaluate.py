import json
import sys
import time
from pathlib import Path

# Ensure root project path is in python path
sys.path.append(str(Path(__file__).parent.parent.absolute()))

from app.services.rag_service import RAGService


def main() -> None:
    dataset = Path("data/ground_truth.json")
    if not dataset.exists():
        raise FileNotFoundError("data/ground_truth.json not found")

    with dataset.open("r", encoding="utf-8") as f:
        cases = json.load(f)

    print(f"Loading RAG Service...")
    service = RAGService()
    results = []

    print(f"\nRunning benchmark evaluation on {len(cases)} queries...\n")
    print(f"{'Query':<60} | {'Source':<25} | {'Score':<6} | {'Latency':<8}")
    print("-" * 108)

    total_latency = 0.0
    cache_hits = 0

    for case in cases:
        start = time.perf_counter()
        try:
            out = service.answer_question(case["query"])
        except Exception as e:
            out = {"answer": f"ERROR: {e}", "source": "error", "score": 0.0, "cached": False}
            
        elapsed_ms = (time.perf_counter() - start) * 1000
        total_latency += elapsed_ms
        
        if out.get("cached", False):
            cache_hits += 1

        short_query = case["query"][:57] + "..." if len(case["query"]) > 60 else case["query"]
        source_str = out["source"][:22] + "..." if len(out["source"]) > 25 else out["source"]
        
        print(f"{short_query:<60} | {source_str:<25} | {out.get('score', 0.0):.4f} | {elapsed_ms:.1f}ms")
        
        results.append(
            {
                "query": case["query"],
                "expected": case["expected_answer"],
                "actual": out["answer"],
                "source": out["source"],
                "score": out.get("score"),
                "cached": out.get("cached", False),
                "latency_ms": round(elapsed_ms, 2),
            }
        )

    # Print summary metrics
    avg_latency = total_latency / len(cases) if cases else 0.0
    print("-" * 108)
    print(f"Average Latency: {avg_latency:.2f} ms")
    print(f"Semantic Cache Hits: {cache_hits} / {len(cases)}")
    
    # Save output report
    report_file = Path("data/evaluation_report.json")
    with report_file.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Full benchmark report saved to {report_file}")


if __name__ == "__main__":
    main()
