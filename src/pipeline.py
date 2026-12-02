from .retrieval import Retrieval
from .llm import generate_answer
from .calculator import calculate

class ElectronicsRAG:
    def __init__(self):
        self.retriever = Retrieval()
        self.chunks = self.retriever.chunks

    def answer(self, question: str, mode: str = "hybrid", top_k: int = 5):
        if mode == "vector":
            results = self.retriever.vector_search(question, k=max(top_k, 5))[:top_k]
        else:
            results = self.retriever.hybrid_search(question, k=15, final_k=top_k)
        sources = []
        seen = set()
        for chunk, score in results:
            key = (chunk["textbook_title"], chunk["pdf_page_number"])
            if key in seen:
                continue
            seen.add(key)
            sources.append({**chunk, "score": score})
        # Optional arithmetic extraction is intentionally conservative: no automatic guessing of formulas.
        calc_text = None
        try:
            import re
            match = re.search(r"(?:calculate|evaluate)\s+([0-9][0-9 .()+*/^eE-]+)", question, re.I)
            if match:
                calc_text = calculate(match.group(1).strip())
        except Exception:
            calc_text = None
        answer = generate_answer(question, sources, calc_text)
        return {"answer": answer, "sources": sources, "calculation": calc_text}
