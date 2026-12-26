"""Hybrid retrieval: semantic vectors (ChromaDB) + BM25 keywords, merged with Reciprocal Rank Fusion."""
import hashlib
import json
import logging
import math
import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from . import config
from .ingest import Chunk, build_chunks

log = logging.getLogger("finbase")

STOPWORDS = set("""a an and any are as at be been by can could do does for from get give has have how i if in
is it its me my of on or our should so that the their there they this to was we what when where which who why
will with would you your finbase please tell about much many need offer offers provide""".split())


def tokenize(text):
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower())  # 1,00,000 -> 100000
    # "10 lakh" / "10L" and "1000000" must match each other
    text = re.sub(r"(\d+(?:\.\d+)?)\s*(?:lakhs?\b|l\b)", lambda m: str(int(float(m[1]) * 100000)), text)
    words = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text)
    # very light plural stemming: charges -> charge
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
            for w in words if w not in STOPWORDS]


@dataclass
class Hit:
    chunk: Chunk
    score: float  # fused rank score
    dense: float | None  # cosine similarity, None in keyword-only mode
    coverage: float  # share of the question's (weighted) words found in the chunk


class Retriever:
    def __init__(self, chunks=None, backend=None):
        self.chunks = chunks or build_chunks()
        self.by_id = {c.id: c for c in self.chunks}
        self.tokens = [tokenize(c.text) for c in self.chunks]
        self.bm25 = BM25Okapi(self.tokens)
        self.embedder = self.collection = None
        if (backend or config.EMBEDDING_BACKEND) == "fastembed":
            try:
                self._build_vector_index()
            except Exception as error:  # e.g. model download blocked
                log.warning("Semantic search unavailable, using keyword search only: %s", error)
                self.embedder = self.collection = None

    @property
    def mode(self):
        return "hybrid" if self.collection is not None else "keyword-only"

    def _build_vector_index(self):
        import chromadb
        from fastembed import TextEmbedding

        self.embedder = TextEmbedding(config.EMBEDDING_MODEL)
        # A fingerprint of model + content: re-embed only when something actually changed.
        fingerprint = hashlib.sha256(
            json.dumps([config.EMBEDDING_MODEL] + [c.text for c in self.chunks]).encode()
        ).hexdigest()[:16]
        client = chromadb.PersistentClient(path=str(config.VECTOR_DB_PATH))
        name = f"finbase-{fingerprint}"
        collection = client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})
        if collection.count() != len(self.chunks):
            log.info("Embedding %d chunks...", len(self.chunks))
            vectors = list(self.embedder.passage_embed([c.text for c in self.chunks], batch_size=32))
            collection.upsert(
                ids=[c.id for c in self.chunks],
                embeddings=[v.tolist() for v in vectors],
                documents=[c.text for c in self.chunks],
                metadatas=[{"source": c.source, "page": c.page, "section": c.section,
                            "category": c.category} for c in self.chunks],
            )
        self.collection = collection

    def _dense(self, query, n):
        vector = next(iter(self.embedder.query_embed(query))).tolist()
        res = self.collection.query(query_embeddings=[vector], n_results=min(n, len(self.chunks)))
        return {i: 1 - d for i, d in zip(res["ids"][0], res["distances"][0])}

    def _keyword(self, words, n):
        scores = self.bm25.get_scores(words)
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:n]
        return {self.chunks[i].id: scores[i] for i in order if scores[i] > 0}

    def _coverage(self, words, index):
        if not words:
            return 0.0
        total = found = 0.0
        present = set(self.tokens[index])
        for w in set(words):
            df = sum(w in t for t in self.tokens)
            weight = math.log(1 + len(self.tokens) / (1 + df))  # rare words matter more
            total += weight
            found += weight * (w in present)
        return found / total

    def search(self, query, k=None, method=None):
        """method: "hybrid" (default), "dense" or "keyword" (the last two are for evaluation)."""
        k = k or config.TOP_K
        method = method or ("hybrid" if self.collection is not None else "keyword")
        words = tokenize(query)
        rankings, dense = [], {}
        if method in ("hybrid", "dense"):
            if self.collection is None:
                raise RuntimeError("Semantic search is not available")
            dense = self._dense(query, 20)
            rankings.append(list(dense))
        if method in ("hybrid", "keyword"):
            rankings.append(list(self._keyword(words, 20)))

        fused = {}
        for ranking in rankings:
            for rank, chunk_id in enumerate(ranking, start=1):
                fused[chunk_id] = fused.get(chunk_id, 0) + 1 / (60 + rank)

        index = {c.id: i for i, c in enumerate(self.chunks)}
        best = sorted(fused, key=lambda i: -fused[i])[:k]
        return [Hit(self.by_id[i], fused[i], dense.get(i), self._coverage(words, index[i])) for i in best]

    @staticmethod
    def is_relevant(hits):
        """Gate 1 against hallucination: skip the LLM when nothing matches the question."""
        return any(
            (h.dense is not None and h.dense >= config.MIN_DENSE_SIMILARITY)
            or h.coverage >= config.MIN_KEYWORD_COVERAGE
            for h in hits
        )
