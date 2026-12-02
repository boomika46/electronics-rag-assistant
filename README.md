# Electronics Book Assistant (Local-PDF RAG)

A Python + Streamlit Retrieval-Augmented Generation assistant for electronics students. It indexes local PDF textbooks, retrieves supporting passages, reranks hybrid results, and answers with exact **textbook title + 1-indexed PDF page** citations.

> **Privacy / repository rule:** PDF files are deliberately excluded from Git. Place your own permitted textbook PDFs in `data/books/`. The app does not download books or use web search to answer questions.

## Features

- **PDF ingestion:** PyMuPDF extraction from multiple PDFs. Each chunk stores `textbook_title`, `pdf_page_number` (1-indexed physical PDF page), section, source filename, and text.
- **Structure-aware chunking:** paragraph-boundary chunking keeps nearby equations and worked examples together; a page's content is not merged with another page, so citations remain exact. For especially dense worked examples, adjust `max_chars` in `src/ingest.py`.
- **Baseline:** dense embedding search using BGE-small + FAISS inner-product similarity.
- **Improved:** dense search + BM25 keyword search, Reciprocal Rank Fusion, then a cross-encoder reranker. The intended challenge flow is top 15 candidates reranked and best 5 passed to the LLM.
- **Numerical support:** SymPy arithmetic helper and an answer prompt that requires givens, formula, substitution, units, and a check. The model must cite the textbook source of any formula.
- **Grounding:** the system prompt prohibits outside knowledge and requires `[Textbook Title, Page X]` citations. If evidence is insufficient, it must say so.
- **UI:** Streamlit chat, retrieval mode selector, source snippets, scores, and optional numerical verification.

## Architecture

```mermaid
flowchart TD
    A[Local PDF textbooks] --> B[PyMuPDF extraction]
    B --> C[Page-aware paragraph chunking]
    C --> D[chunks.jsonl with title and 1-indexed page]
    D --> E[BGE sentence embeddings]
    E --> F[FAISS vector index]
    D --> G[BM25 keyword index]
    F --> H[Baseline vector retrieval]
    F --> I[Hybrid retrieval]
    G --> I
    I --> J[Reciprocal Rank Fusion: top 15]
    J --> K[Cross-encoder reranker: best 5]
    H --> L[Strictly grounded LLM]
    K --> L
    L --> M[Streamlit answer + citations + snippets]
    N[SymPy arithmetic check] --> L
```

## Quick start

Python 3.10–3.12 recommended.

```bash
git clone <your-repository-url>
cd electronics-rag-assistant
python -m venv .venv
# Windows: .venv\\Scripts\\activate
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

Add your API key to `.env` as `OPENAI_API_KEY=...`. The LLM is used only to compose an answer from retrieved local passages; retrieval itself runs against the local PDF index.

Copy PDFs you are allowed to use into `data/books/` (do not commit them), then:

```bash
python -m src.ingest
streamlit run app.py
```

The first run downloads embedding and reranker model weights from Hugging Face. For an offline deployment, pre-cache those models and set `HF_HOME` accordingly. No textbook content is sent to a vector database service; FAISS and BM25 run locally. Retrieved excerpts are sent to the configured LLM API when answering.

## Benchmark: baseline vs improved retrieval

The benchmark uses the same 10 questions for both modes and counts a hit when the expected `(textbook_title, pdf_page_number)` occurs in the first five retrieved results.

```bash
python -m evaluation.run_eval
```

This writes `evaluation/benchmark_results.csv` with per-question retrieved pages and hit flags, and prints top-5 hit rate for both modes.

| Method | Candidates before final selection | Reranking | Top-5 hit rate |
|---|---:|---|---:|
| Baseline vector | 5 | No | Run `python -m evaluation.run_eval` |
| Improved hybrid | 15 fused candidates | Cross-encoder → 5 | Run `python -m evaluation.run_eval` |

**Important:** No benchmark score is claimed in this template. Run the evaluation against the exact PDFs you place in `data/books/`, then replace this table with the measured rates and include the generated CSV in your submission if desired. The starter expected pages are physical PDF pages and should be checked against your particular textbook editions.

## Project structure

```text
.
├── app.py
├── src/
│   ├── config.py
│   ├── ingest.py
│   ├── retrieval.py
│   ├── calculator.py
│   ├── llm.py
│   └── pipeline.py
├── data/books/              # local PDFs; ignored by Git
├── storage/                 # generated indexes; ignored by Git
├── evaluation/
│   ├── questions.json
│   └── run_eval.py
├── .env.example
├── .gitignore
└── requirements.txt
```

## Metadata and citation policy

- `pdf_page_number` is the physical PDF page position starting at 1, not the printed page label in the book.
- `textbook_title` uses PDF document metadata when available; otherwise the filename stem is used. To guarantee the exact displayed title, set the PDF metadata title or edit the title assignment in `src/ingest.py`.
- Each chunk remains tied to one PDF page. The LLM is instructed to cite only source metadata supplied alongside the excerpt.
- Retrieval is evidence selection, not proof of correctness. Check source snippets and validate numerical answers.

## Limitations / next improvements

- PDF text extraction may not capture text embedded only in circuit diagrams or scanned pages. Add OCR / image extraction for such books.
- Paragraph chunking preserves page boundaries and nearby equation/example text, but complex multi-page worked examples may need section-aware stitching with multi-page citations.
- The calculator is deliberately conservative and only evaluates simple arithmetic expressions detected in the question; it does not infer a circuit equation from a diagram.
- For stronger production grounding, validate citations against retrieved chunk IDs after generation and reject unsupported citation strings.
- Add a human-labelled evaluation set with all acceptable supporting pages for a reliable benchmark.
