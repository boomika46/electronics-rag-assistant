
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

from .config import (
    CHUNKS_PATH,
    BM25_PATH,
    INDEX_DIR,
    EMBEDDING_MODEL,
    RERANKER_MODEL,
    TOP_CANDIDATES,
)


CHROMA_PATH = INDEX_DIR / "chroma_db"


def tokenize(text: str) -> list[str]:
    import re
    return re.findall(r"[A-Za-z0-9]+(?:\.[0-9]+)?|[Ωμµ]", text.lower())


class Retrieval:
    def __init__(self):
        if not CHUNKS_PATH.exists():
            raise FileNotFoundError(
                "Index missing. Run `python -m src.ingest` first."
            )

        self.chunks = [
            json.loads(line)
            for line in CHUNKS_PATH.read_text(encoding="utf-8").splitlines()
            if line
        ]

        self.embedder = SentenceTransformer(EMBEDDING_MODEL)
        self.reranker = CrossEncoder(RERANKER_MODEL)

        # Create or connect to the persistent ChromaDB database.
        self.client = chromadb.PersistentClient(path=str(CHROMA_PATH))

        self.collection = self.client.get_or_create_collection(
            name="electronics_chunks",
            metadata={"hnsw:space": "cosine"},
        )

        if (
            self.collection.count() == len(self.chunks)
            and BM25_PATH.exists()
        ):
            with BM25_PATH.open("rb") as f:
                self.bm25 = pickle.load(f)
        else:
            self.build()

    def build(self):
        INDEX_DIR.mkdir(parents=True, exist_ok=True)

        texts = [chunk["text"] for chunk in self.chunks]

        # Generate embeddings.
        vectors = self.embedder.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

        # Clear old ChromaDB records before rebuilding.
        existing_ids = self.collection.get()["ids"]
        if existing_ids:
            self.collection.delete(ids=existing_ids)

        # Store embeddings in ChromaDB.
        if texts:
            self.collection.add(
                ids=[str(i) for i in range(len(texts))],
                embeddings=np.asarray(vectors, dtype="float32").tolist(),
                documents=texts,
            )

        # Build the BM25 keyword-search index.
        self.bm25 = BM25Okapi([tokenize(text) for text in texts])

        with BM25_PATH.open("wb") as f:
            pickle.dump(self.bm25, f)

    def vector_search(self, query: str, k: int = TOP_CANDIDATES):
        if not self.chunks:
            return []

        query_vector = self.embedder.encode(
            [query],
            normalize_embeddings=True,
        )

        results = self.collection.query(
            query_embeddings=np.asarray(
                query_vector, dtype="float32"
            ).tolist(),
            n_results=min(k, len(self.chunks)),
            include=["distances"],
        )

        found = []

        ids = results["ids"][0]
        distances = results["distances"][0]

        for item_id, distance in zip(ids, distances):
            chunk_index = int(item_id)
            similarity = 1.0 - float(distance)

            found.append(
                (self.chunks[chunk_index], similarity)
            )

        return found

    def hybrid_search(
        self,
        query: str,
        k: int = TOP_CANDIDATES,
        final_k: int = 5,
    ):
        dense = self.vector_search(query, k)

        bm_scores = self.bm25.get_scores(tokenize(query))
        bm_ids = np.argsort(bm_scores)[::-1][:k]

        # Reciprocal-rank fusion combines both search methods.
        fused = {}

        for rank, (chunk, _) in enumerate(dense, 1):
            fused[chunk["chunk_id"]] = [
                chunk,
                1.0 / (60 + rank),
            ]

        for rank, idx in enumerate(bm_ids, 1):
            chunk = self.chunks[int(idx)]

            fused.setdefault(
                chunk["chunk_id"], [chunk, 0.0]
            )[1] += 1.0 / (60 + rank)

        candidates = sorted(
            fused.values(),
            key=lambda x: x[1],
            reverse=True,
        )[:k]

        pairs = [
            (query, item[0]["text"])
            for item in candidates
        ]

        scores = self.reranker.predict(pairs) if pairs else []

        reranked = sorted(
            [
                (item[0], float(score))
                for item, score in zip(candidates, scores)
            ],
            key=lambda x: x[1],
            reverse=True,
        )

        return reranked[:final_k]
