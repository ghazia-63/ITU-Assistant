"""Evaluate the assistant on a labelled test set.

Retrieval metrics (no API key needed):
  - Hit@k        : share of questions with at least one relevant page in the top k
  - Precision@k  : share of the top-k retrieved chunks that come from a relevant page
  - MRR          : mean reciprocal rank of the first relevant chunk
  Compared for three retrievers: TF-IDF keyword baseline, sentence-transformer embeddings (FAISS),
  and hybrid reciprocal-rank fusion of both (the one the chatbot uses).

Answer metrics (add --answers; runs fully offline, no API key):
  - Keyword accuracy : the answer contains the expected key facts
  - Cited            : the answer contains at least one [n] citation
  - Abstention       : out-of-scope questions are correctly declined

  Each answer generator is scored separately: the local LLM and the extractive (no-LLM) baseline.

Usage: python src/evaluate.py [--answers] [--generators local extractive] [--k 5]
Writes eval/results_retrieval.csv, eval/results_answers.csv, eval/summary.json
"""
from __future__ import annotations

import argparse
import json
import re

import pandas as pd

from config import ROOT
from rag import get_retriever

EVAL = ROOT / "eval"


def is_relevant(url: str, patterns: list[str]) -> bool:
    return any(p.lower() in url.lower() for p in patterns)


def retrieval_metrics(name, search, tests, k):
    rows = []
    for t in tests:
        if not t["relevant_urls"]:
            continue  # out-of-scope questions have no relevant page
        hits = search(t["question"], k)
        rel = [is_relevant(h.url, t["relevant_urls"]) for h in hits]
        first = next((i for i, r in enumerate(rel) if r), None)
        rows.append({"retriever": name, "question": t["question"], "hit": int(any(rel)),
                     "precision": sum(rel) / k, "rr": 0 if first is None else 1 / (first + 1),
                     "top_url": hits[0].url if hits else "", "top_score": hits[0].score if hits else 0})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--answers", action="store_true", help="also generate and score answers (offline, no API key)")
    ap.add_argument("--generators", nargs="+", default=["local", "extractive"], choices=["local", "extractive"])
    args = ap.parse_args()

    tests = json.loads((EVAL / "test_questions.json").read_text(encoding="utf-8"))
    r = get_retriever()
    rows = retrieval_metrics("tfidf_baseline", lambda q, k: r.search(q, k, mode="sparse"), tests, args.k)
    rows += retrieval_metrics("embeddings_faiss", lambda q, k: r.search(q, k, mode="dense"), tests, args.k)
    rows += retrieval_metrics("hybrid_rrf", lambda q, k: r.search(q, k, mode="hybrid"), tests, args.k)
    rdf = pd.DataFrame(rows)
    rdf.to_csv(EVAL / "results_retrieval.csv", index=False)
    summary = {"k": args.k, "n_questions": len(tests), "n_in_scope": sum(bool(t["relevant_urls"]) for t in tests),
               "retrieval": rdf.groupby("retriever").agg(hit_at_k=("hit", "mean"), precision_at_k=("precision", "mean"),
                                                        mrr=("rr", "mean")).round(3).to_dict(orient="index")}

    if args.answers:
        from rag import answer
        arows = []
        for gen in args.generators:
            for n, t in enumerate(tests, 1):
                a = answer(t["question"], generator=gen)
                print(f"[{gen} {n}/{len(tests)}] {a.latency_s:.1f}s  {t['question']}", flush=True)
                text = a.text.lower()
                kw = t.get("answer_keywords", [])
                kw_hit = sum(k.lower() in text for k in kw) / len(kw) if kw else None
                arows.append({"generator": gen, "question": t["question"], "in_scope": bool(t["relevant_urls"]),
                              "answered": a.answered, "keyword_recall": kw_hit,
                              "correct": (kw_hit is not None and kw_hit >= 0.5) if t["relevant_urls"] else (not a.answered),
                              "cited": bool(re.search(r"\[\d+\]", a.text)), "latency_s": round(a.latency_s, 2),
                              "used": a.usage.get("generator", gen), "answer": a.text})
        adf = pd.DataFrame(arows)
        adf.to_csv(EVAL / "results_answers.csv", index=False)
        summary["answers"] = {}
        for gen, g in adf.groupby("generator", sort=False):
            ins, oos = g[g.in_scope], g[~g.in_scope]
            summary["answers"][gen] = {
                "answer_accuracy_in_scope": round(float(ins.correct.mean()), 3),
                "mean_keyword_recall_in_scope": round(float(ins.keyword_recall.mean()), 3),
                "citation_rate_in_scope": round(float(ins.cited.mean()), 3),
                "abstention_accuracy_out_of_scope": round(float(oos.correct.mean()), 3) if len(oos) else None,
                "mean_latency_s": round(float(g.latency_s.mean()), 2)}

    (EVAL / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
