"""Retrieval + Claude answer generation with numbered source citations."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from functools import lru_cache

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from config import CLAUDE_MODEL, EMBED_MODEL, INDEX_DIR, MIN_SCORE, TOP_K

SYSTEM_PROMPT = """You are the ITU Campus Assistant for the Information Technology University (ITU), Lahore.
Answer questions using ONLY the numbered sources provided from the public itu.edu.pk website.
- Cite every fact with the source number in square brackets, like [1] or [2][3].
- If the sources do not contain the answer, say clearly that you could not find it on the ITU website
  and suggest which ITU office or page the student could check. Start such a reply with "NOT_FOUND:".
- Be concise and friendly. Use short bullet points for lists. Do not invent dates, fees or names."""


@dataclass
class Hit:
    score: float
    url: str
    title: str
    text: str


@dataclass
class Answer:
    question: str
    text: str
    sources: list[Hit]
    top_score: float
    answered: bool
    latency_s: float
    usage: dict = field(default_factory=dict)


class Retriever:
    def __init__(self):
        self.index = faiss.read_index(str(INDEX_DIR / "faiss.index"))
        self.chunks = [json.loads(l) for l in (INDEX_DIR / "chunks.jsonl").open(encoding="utf-8")]
        self.model = SentenceTransformer(EMBED_MODEL)
        # keyword index for hybrid search (catches exact names, emails, acronyms)
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.tfidf = TfidfVectorizer(stop_words="english", sublinear_tf=True, ngram_range=(1, 2))
        self.tfidf_matrix = self.tfidf.fit_transform([c["text"] for c in self.chunks])

    def embed(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True).astype(np.float32)

    def _dense(self, query: str, n: int):
        scores, ids = self.index.search(self.embed([query]), n)
        return [(int(i), float(s)) for s, i in zip(scores[0], ids[0]) if i >= 0]

    def _sparse(self, query: str, n: int):
        s = (self.tfidf_matrix @ self.tfidf.transform([query]).T).toarray().ravel()
        top = np.argsort(-s)[:n]
        return [(int(i), float(s[i])) for i in top if s[i] > 0]

    def search(self, query: str, k: int = TOP_K, mode: str = "hybrid") -> list[Hit]:
        """mode: 'dense' (embeddings), 'sparse' (TF-IDF) or 'hybrid' (reciprocal rank fusion of both).
        The returned score is always the cosine similarity of the embedding, so it is comparable across modes."""
        n = k * 4
        dense = self._dense(query, n if mode != "hybrid" else 50)
        cos = dict(dense)
        if mode == "dense":
            ranked = [i for i, _ in dense]
        elif mode == "sparse":
            ranked = [i for i, _ in self._sparse(query, n)]
        else:  # Reciprocal Rank Fusion (Cormack et al., 2009), k=60
            rrf: dict[int, float] = {}
            for lst in (dense, self._sparse(query, 50)):
                for rank, (i, _) in enumerate(lst):
                    rrf[i] = rrf.get(i, 0) + 1 / (60 + rank)
            ranked = sorted(rrf, key=rrf.get, reverse=True)
        if any(i not in cos for i in ranked[:n]):
            q = self.embed([query])[0]
            emb = self.index.reconstruct_batch([i for i in ranked[:n]])
            cos.update({i: float(e @ q) for i, e in zip(ranked[:n], emb)})
        hits, per_url = [], {}
        for i in ranked:
            s = cos.get(i, 0.0)
            c = self.chunks[i]
            # at most 2 chunks per page so answers cite a variety of pages
            if per_url.get(c["url"], 0) >= 2:
                continue
            per_url[c["url"]] = per_url.get(c["url"], 0) + 1
            hits.append(Hit(float(s), c["url"], c["title"], c["text"]))
            if len(hits) == k:
                break
        return hits


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    return Retriever()


def build_prompt(question: str, hits: list[Hit]) -> str:
    blocks = [f"[{n}] {h.title} ({h.url})\n{h.text}" for n, h in enumerate(hits, 1)]
    return "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def _client():
    import anthropic  # imported lazily so retrieval-only evaluation works without a key
    return anthropic.Anthropic()  # reads ANTHROPIC_API_KEY (or `ant auth login` profile)


def generate(question: str, hits: list[Hit], history: list[dict] | None = None, on_text=None) -> tuple[str, dict]:
    """Stream an answer from Claude. on_text(chunk) is called for live UI updates."""
    messages = list(history or []) + [{"role": "user", "content": build_prompt(question, hits)}]
    client = _client()
    with client.beta.messages.stream(
        model=CLAUDE_MODEL,
        max_tokens=4000,
        system=SYSTEM_PROMPT,
        messages=messages,
        output_config={"effort": "low"},  # simple Q&A: low effort keeps it fast and cheap
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",  # if a request is declined, the API retries on a fallback model
    ) as stream:
        for event in stream:
            if on_text and event.type == "content_block_delta" and getattr(event.delta, "type", "") == "text_delta":
                on_text(event.delta.text)
        msg = stream.get_final_message()
    if msg.stop_reason == "refusal":
        return "NOT_FOUND: Sorry, I can't help with that request.", {}
    text = "".join(b.text for b in msg.content if b.type == "text")
    usage = {"input_tokens": msg.usage.input_tokens, "output_tokens": msg.usage.output_tokens}
    return text, usage


def answer(question: str, history: list[dict] | None = None, on_text=None) -> Answer:
    t0 = time.time()
    hits = get_retriever().search(question)
    top = hits[0].score if hits else 0.0
    text, usage = generate(question, hits, history, on_text)
    answered = not text.strip().startswith("NOT_FOUND")
    text = text.replace("NOT_FOUND:", "").strip()
    return Answer(question, text, hits, top, answered and top >= MIN_SCORE, time.time() - t0, usage)
