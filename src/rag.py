"""Retrieval + offline answer generation with numbered source citations. No API key needed.

Two generators (choose with the GENERATOR env var or the sidebar in the app):
  local      - a small open instruct model (default Qwen2.5-1.5B-Instruct, Apache-2.0) run on the CPU with
               Hugging Face transformers. Downloaded once from Hugging Face, then works offline.
  extractive - no language model: ranks the sentences of the retrieved chunks by similarity to the question
               and returns the best ones with their citations. Instant, and used automatically if the local
               model cannot be loaded.
"""
from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass, field
from functools import lru_cache

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from config import (EMBED_MODEL, EXTRACTIVE_MIN_SIM, GENERATOR, INDEX_DIR, LOCAL_MODEL, MAX_NEW_TOKENS, MIN_SCORE,
                    PROMPT_CHUNK_WORDS, TOP_K)

SYSTEM_PROMPT = """You are the ITU Campus Assistant for the Information Technology University (ITU), Lahore.
Answer the question using ONLY the numbered sources from the public itu.edu.pk website.
Rules:
- After every fact, write the number of the source it comes from in square brackets, like [1] or [2].
- If the sources do not answer the question, reply exactly: NOT_FOUND: I could not find this on the ITU website.
- Be short: at most 5 sentences or bullet points. Never invent dates, fees, names or numbers."""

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


def _trim(text: str, n_words: int) -> str:
    words = text.split()
    return text if len(words) <= n_words else " ".join(words[:n_words]) + " ..."


def build_prompt(question: str, hits: list[Hit]) -> str:
    blocks = [f"[{n}] {h.title} ({h.url})\n{_trim(h.text, PROMPT_CHUNK_WORDS)}" for n, h in enumerate(hits, 1)]
    return "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}\nAnswer (cite sources as [n]):"


# ---------------------------------------------------------------- sentence helpers
# sentence boundary, but not after common abbreviations such as "Prof." or "Dr."
_ABBR = r"(?<!\bDr\.)(?<!\bProf\.)(?<!\bMr\.)(?<!\bMs\.)(?<!\bNo\.)(?<!\bSt\.)(?<!\bvs\.)"
_SENT_SPLIT = re.compile(r"(?<=[.!?])" + _ABBR + r"\s+(?=[A-Z0-9\"'(])|\n+")


def _sentences(text: str, max_words: int = 35) -> list[str]:
    """Split into sentences. Web text often has long runs without full stops (menus, contact lists),
    so runs longer than max_words are cut into windows of max_words."""
    out = []
    for s in _SENT_SPLIT.split(text.replace("Previous Next", " ")):
        words = s.strip(" -•*\t").split()
        for i in range(0, len(words), max_words):
            w = words[i:i + max_words]
            if len(w) >= 4:
                out.append(" ".join(w))
    return out


def _add_missing_citations(text: str, hits: list[Hit]) -> str:
    """Small models sometimes forget the [n] markers. For each answer sentence without one, attach the
    source whose sentences are most similar to it (post-hoc citation attribution, cosine >= 0.5)."""
    if not hits:
        return text
    r = get_retriever()
    cands, owner = [], []
    for n, h in enumerate(hits, 1):
        for s in _sentences(h.text) or [h.text[:300]]:
            cands.append(s)
            owner.append(n)
    cand_emb = r.embed(cands)
    lines = text.split("\n")
    for li, line in enumerate(lines):
        parts = re.split(r"(?<=[.!?])" + _ABBR + r"\s+", line)
        for pi, part in enumerate(parts):
            if len(part.split()) < 4 or re.search(r"\[\d+\]", part):
                continue
            sims = cand_emb @ r.embed([part])[0]
            j = int(np.argmax(sims))
            if sims[j] >= 0.5:
                m = re.match(r"^(.*?)([.!?]?)$", part, re.S)
                parts[pi] = f"{m.group(1)} [{owner[j]}]{m.group(2)}"
        lines[li] = " ".join(parts)
    return "\n".join(lines)


# ---------------------------------------------------------------- extractive generator
def generate_extractive(question: str, hits: list[Hit], n_sentences: int = 4) -> tuple[str, dict]:
    """Rank every sentence of the retrieved chunks by 0.7 * cosine similarity to the question
    + 0.3 * keyword overlap, keep the best few (max 2 per source), and cite each one."""
    if not hits:
        return "NOT_FOUND: I could not find this on the ITU website.", {}
    r = get_retriever()
    sents, owner = [], []
    for n, h in enumerate(hits, 1):
        for s in _sentences(h.text):
            if s.endswith("?"):  # skip FAQ questions, keep their answers
                continue
            sents.append(s)
            owner.append(n)
    if not sents:
        return "NOT_FOUND: I could not find this on the ITU website.", {}
    q_words = {w for w in re.findall(r"[a-z0-9@.]+", question.lower()) if len(w) > 2}
    sims = r.embed(sents) @ r.embed([question])[0]
    overlap = np.array([len(q_words & set(re.findall(r"[a-z0-9@.]+", s.lower()))) / max(len(q_words), 1)
                        for s in sents])
    if sims.max() < EXTRACTIVE_MIN_SIM:
        return "NOT_FOUND: I could not find this on the ITU website.", {"generator": "extractive"}
    score = 0.7 * sims + 0.3 * overlap
    picked, per_src = [], {}
    for i in np.argsort(-score):
        if len(picked) == n_sentences or score[i] < 0.25:
            break
        if per_src.get(owner[i], 0) >= 2 or any(sents[i] == sents[j] for j in picked):
            continue
        per_src[owner[i]] = per_src.get(owner[i], 0) + 1
        picked.append(i)
    if not picked:
        return "NOT_FOUND: I could not find this on the ITU website.", {}
    text = "From the ITU website:\n\n" + "\n".join(f"- {sents[i].rstrip('.')}. [{owner[i]}]" for i in picked)
    return text, {"generator": "extractive"}


# ---------------------------------------------------------------- local LLM generator
@lru_cache(maxsize=1)
def _local_llm():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(max(1, torch.get_num_threads()))
    tok = AutoTokenizer.from_pretrained(LOCAL_MODEL)
    model = AutoModelForCausalLM.from_pretrained(LOCAL_MODEL, dtype=torch.float32)
    model.eval()
    return tok, model


def local_llm_available() -> bool:
    try:
        _local_llm()
        return True
    except Exception:  # noqa: BLE001 - missing torch/transformers or model not downloadable
        return False


def generate_local(question: str, hits: list[Hit], history: list[dict] | None = None, on_text=None) -> tuple[str, dict]:
    """Greedy decoding with a local open model; streams tokens through on_text."""
    import torch
    from transformers import TextIteratorStreamer
    tok, model = _local_llm()
    # keep only the last exchange of history: small models get confused by long contexts
    hist = [{"role": m["role"], "content": _trim(m["content"], 80)} for m in (history or [])[-2:]]
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + hist + \
               [{"role": "user", "content": build_prompt(question, hits)}]
    ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    kwargs = dict(**ids, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, repetition_penalty=1.05,
                  streamer=streamer, pad_token_id=tok.eos_token_id)
    th = threading.Thread(target=lambda: model.generate(**kwargs))
    with torch.inference_mode():
        th.start()
        buf = []
        for piece in streamer:
            buf.append(piece)
            if on_text:
                on_text(piece)
        th.join()
    text = "".join(buf).strip()
    if "NOT_FOUND" not in text:
        text = _add_missing_citations(text, hits)
    n_out = len(tok("".join(buf))["input_ids"])
    return text, {"input_tokens": int(ids["input_ids"].shape[1]), "output_tokens": n_out, "generator": "local"}


def generate(question: str, hits: list[Hit], history: list[dict] | None = None, on_text=None,
             generator: str | None = None) -> tuple[str, dict]:
    generator = generator or GENERATOR
    if generator == "local":
        try:
            return generate_local(question, hits, history, on_text)
        except Exception as e:  # noqa: BLE001 - fall back to extractive if the model can't load
            text, usage = generate_extractive(question, hits)
            usage["fallback_reason"] = f"{type(e).__name__}: {e}"
            if on_text:
                on_text(text)
            return text, usage
    text, usage = generate_extractive(question, hits)
    if on_text:
        on_text(text)
    return text, usage


def answer(question: str, history: list[dict] | None = None, on_text=None, generator: str | None = None) -> Answer:
    t0 = time.time()
    hits = get_retriever().search(question)
    top = hits[0].score if hits else 0.0
    if top < MIN_SCORE:
        # nothing on the website is close enough: decline without generating (saves CPU, avoids guessing)
        text, usage = ("NOT_FOUND: I could not find this on the ITU website. Try the admissions office "
                       "(admission@itu.edu.pk) or the relevant page on itu.edu.pk."), {"generator": "gate"}
        if on_text:
            on_text(text)
    else:
        text, usage = generate(question, hits, history, on_text, generator)
    answered = "NOT_FOUND" not in text
    text = text.replace("NOT_FOUND:", "").strip()
    return Answer(question, text, hits, top, answered and top >= MIN_SCORE, time.time() - t0, usage)
