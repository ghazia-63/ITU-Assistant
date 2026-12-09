"""Data-science layer over the query log: topic clustering, trends and unanswered questions.

Clustering: questions are embedded with the same sentence-transformer used for retrieval,
k is chosen by silhouette score (k = 2..8), KMeans groups the questions, and each cluster is
labelled with its top c-TF-IDF terms (class-based TF-IDF, as in BERTopic).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics import silhouette_score

EXTRA_STOP = {"itu", "university", "does", "do", "is", "what", "how", "can", "i", "tell", "me", "about", "information",
              "technology", "please", "know", "want", "there", "offer", "available", "does", "students"}


def cluster_questions(questions: list[str], embed_fn, k_range=range(4, 11), seed: int = 42) -> tuple[pd.DataFrame, dict]:
    """Cluster the DISTINCT questions (so one popular question can't dominate the geometry).
    Returns (dataframe: question, times_asked, cluster, topic, x, y) and info (chosen k, silhouette per k)."""
    freq = pd.Series(list(questions)).str.strip().value_counts()
    qs = freq.index.tolist()
    if len(qs) < 4:
        return (pd.DataFrame({"question": qs, "times_asked": freq.values, "cluster": 0, "topic": "all questions"}),
                {"k": 1, "silhouette": {}})
    X = embed_fn(qs)
    sil = {}
    for k in k_range:
        if k >= len(qs):
            break
        labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)
        sil[k] = float(silhouette_score(X, labels, metric="cosine"))
    best_k = max(sil, key=sil.get)
    labels = KMeans(n_clusters=best_k, n_init=10, random_state=seed).fit_predict(X)

    df = pd.DataFrame({"question": qs, "times_asked": freq.values, "cluster": labels})
    names = c_tfidf_labels(df)
    df["topic"] = df["cluster"].map(names)
    # 2-D projection for plotting
    from sklearn.decomposition import PCA
    xy = PCA(n_components=2, random_state=seed).fit_transform(X)
    df["x"], df["y"] = xy[:, 0], xy[:, 1]
    return df, {"k": best_k, "silhouette": sil}


def c_tfidf_labels(df: pd.DataFrame, top_n: int = 3) -> dict[int, str]:
    docs = df.groupby("cluster")["question"].apply(lambda s: " ".join(s))
    cv = CountVectorizer(stop_words=list(ENGLISH_STOP_WORDS | EXTRA_STOP), ngram_range=(1, 2), min_df=1)
    tf = cv.fit_transform(docs.values).toarray().astype(float)
    tf = tf / np.maximum(tf.sum(axis=1, keepdims=True), 1)
    idf = np.log(1 + tf.shape[0] / np.maximum((tf > 0).sum(axis=0), 1))
    scores = tf * idf
    vocab = np.array(cv.get_feature_names_out())
    return {c: ", ".join(vocab[np.argsort(-scores[i])[:top_n]]) for i, c in enumerate(docs.index)}


def daily_trends(df: pd.DataFrame) -> pd.DataFrame:
    d = df.set_index("ts").resample("D").agg(
        queries=("question", "count"), answered_rate=("answered", "mean"), avg_top_score=("top_score", "mean"))
    return d.reset_index()


def unanswered(df: pd.DataFrame) -> pd.DataFrame:
    """Questions the bot could not answer, or that users marked unhelpful - content gaps for ITU."""
    mask = (df["answered"] == 0) | (df["feedback"] == -1)
    return (df[mask].groupby("question")
            .agg(times_asked=("id", "count"), best_score=("top_score", "max"), last_asked=("ts", "max"))
            .sort_values(["times_asked", "best_score"], ascending=[False, True]).reset_index())


def top_sources(df: pd.DataFrame, n: int = 15) -> pd.DataFrame:
    urls = df["source_urls"].dropna().str.split("\n").explode()
    return urls.value_counts().head(n).rename_axis("url").reset_index(name="times_cited")
