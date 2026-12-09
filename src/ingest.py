"""Chunk crawled pages, embed with sentence-transformers and build a FAISS index.

Usage: python src/ingest.py
Outputs data/index/{faiss.index, chunks.jsonl}
"""
import json

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from config import CHUNK_OVERLAP, CHUNK_WORDS, EMBED_MODEL, INDEX_DIR, PAGES


def chunk_text(text: str, size: int = CHUNK_WORDS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Paragraph-aware sliding window: pack lines into ~size-word chunks with overlap."""
    words_per_line = [(l, len(l.split())) for l in text.split("\n") if l.strip()]
    chunks, cur, cur_len = [], [], 0
    for line, n in words_per_line:
        if cur_len + n > size and cur:
            chunks.append(" ".join(cur))
            # carry the tail of the previous chunk as overlap
            tail = " ".join(cur).split()[-overlap:]
            cur, cur_len = [" ".join(tail)], len(tail)
        cur.append(line)
        cur_len += n
    if cur and cur_len > 15:
        chunks.append(" ".join(cur))
    return chunks


def main():
    pages = [json.loads(l) for l in PAGES.open(encoding="utf-8")]
    seen_text = set()
    chunks = []
    for p in pages:
        for i, c in enumerate(chunk_text(p["text"])):
            key = c[:300]
            if key in seen_text:  # boilerplate repeated across pages
                continue
            seen_text.add(key)
            chunks.append({"id": len(chunks), "url": p["url"], "title": p["title"],
                           "section": p["section"], "chunk_no": i,
                           "text": f"{p['title']}: {c}"})
    print(f"{len(pages)} pages -> {len(chunks)} chunks")

    model = SentenceTransformer(EMBED_MODEL)
    emb = model.encode([c["text"] for c in chunks], batch_size=64, show_progress_bar=True,
                       normalize_embeddings=True).astype(np.float32)
    index = faiss.IndexFlatIP(emb.shape[1])  # inner product on unit vectors = cosine similarity
    index.add(emb)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_DIR / "faiss.index"))
    np.save(INDEX_DIR / "embeddings.npy", emb)
    with (INDEX_DIR / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print("index written to", INDEX_DIR)


if __name__ == "__main__":
    main()
