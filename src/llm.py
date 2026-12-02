import os
from openai import OpenAI
from .config import OPENAI_MODEL

SYSTEM_PROMPT = """You are an Electronics Textbook Assistant.
Use ONLY the supplied retrieved excerpts from the user's local PDF textbooks.
Do not use prior knowledge, web knowledge, or plausible assumptions to fill gaps.
If the excerpts do not directly support the answer, say: "I could not find sufficient evidence for this in the indexed textbooks."
Every factual claim must have an exact citation in this format: [Textbook Title, Page X].
Use the supplied textbook_title and 1-indexed pdf_page_number exactly. Never invent a page or title.
For numerical questions: identify givens, state the textbook-supported formula, substitute values with units, show arithmetic step by step, and check units and the result. If a calculator result is supplied, use it as an arithmetic check, not as a source of facts.
If retrieved passages conflict or are ambiguous, state that clearly and cite the relevant pages.
Do not cite a source unless its excerpt supports the associated statement."""

def generate_answer(question: str, contexts: list[dict], calculation: str | None = None) -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set. Add it to .env or the environment.")
    client = OpenAI(api_key=api_key)
    evidence = "\n\n".join(
        f"[SOURCE {i+1}]\nTextbook: {c['textbook_title']}\nPDF page: {c['pdf_page_number']}\nSection: {c.get('section','')}\nExcerpt:\n{c['text']}"
        for i, c in enumerate(contexts)
    )
    user = f"Question: {question}\n\nRetrieved evidence:\n{evidence}"
    if calculation:
        user += f"\n\nVerified arithmetic (optional support): {calculation}"
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        temperature=0,
        messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
    )
    return response.choices[0].message.content or "I could not generate an answer."
