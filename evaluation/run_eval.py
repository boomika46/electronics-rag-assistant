"""Compare vector-only and hybrid retrieval using expected supporting pages."""
import json, csv
from pathlib import Path
from src.retrieval import Retrieval
from src.config import ROOT

def main():
    questions = json.loads((ROOT / "evaluation" / "questions.json").read_text())
    rag = Retrieval()
    rows = []
    for item in questions:
        for mode in ("vector", "hybrid"):
            results = rag.vector_search(item["question"], 5) if mode == "vector" else rag.hybrid_search(item["question"], 15, 5)
            hit = any(c["textbook_title"] == item["expected_title"] and c["pdf_page_number"] == item["expected_page"] for c, _ in results[:5])
            rows.append({
                "question": item["question"], "mode": mode,
                "expected_title": item["expected_title"], "expected_page": item["expected_page"],
                "top5_hit": int(hit),
                "retrieved": " | ".join(f"{c['textbook_title']} p.{c['pdf_page_number']}" for c, _ in results[:5])
            })
    out = ROOT / "evaluation" / "benchmark_results.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    for mode in ("vector", "hybrid"):
        subset = [r for r in rows if r["mode"] == mode]
        print(f"{mode}: {sum(r['top5_hit'] for r in subset)}/{len(subset)} = {sum(r['top5_hit'] for r in subset)/len(subset):.1%}")
    print(f"Detailed log: {out}")

if __name__ == "__main__":
    main()
