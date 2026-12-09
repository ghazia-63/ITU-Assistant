"""ITU Campus Assistant - Streamlit UI: Chat, Analytics dashboard, Evaluation."""
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import analytics  # noqa: E402
import query_log  # noqa: E402
from config import ROOT  # noqa: E402
from rag import answer, get_retriever  # noqa: E402

# Fixed categorical order (validated colour-blind-safe palette); never cycled.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
PRIMARY = SERIES[0]
LAYOUT = dict(margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
              font=dict(color="#666666"), hoverlabel=dict(bgcolor="white"))

st.set_page_config(page_title="ITU Campus Assistant", page_icon="🎓", layout="wide")


@st.cache_resource(show_spinner="Loading search index...")
def retriever():
    return get_retriever()


def chat_page():
    st.title("🎓 ITU Campus Assistant")
    st.caption("Ask about admissions, programs, faculty, fees, research labs and campus life. "
               "Answers come from the public itu.edu.pk website, with sources.")
    retriever()
    st.session_state.setdefault("messages", [])
    for i, m in enumerate(st.session_state.messages):
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("sources"):
                render_sources(m["sources"])
            if m.get("qid"):
                feedback_buttons(m["qid"], i)

    if q := st.chat_input("e.g. What undergraduate programs does ITU offer?"):
        st.session_state.messages.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            box, buf = st.empty(), []

            def on_text(t):
                buf.append(t)
                box.markdown("".join(buf) + "▌")
            # last 3 exchanges as plain-text history for follow-up questions
            hist = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages[-7:-1]]
            try:
                ans = answer(q, history=hist, on_text=on_text)
            except Exception as e:  # noqa: BLE001
                box.error(f"Could not reach Claude: {e}. Is ANTHROPIC_API_KEY set?")
                return
            box.markdown(ans.text)
            srcs = [{"n": n, "title": h.title, "url": h.url, "score": round(h.score, 3)} for n, h in enumerate(ans.sources, 1)]
            render_sources(srcs)
            qid = query_log.log(ans)
        st.session_state.messages.append({"role": "assistant", "content": ans.text, "sources": srcs, "qid": qid})
        st.rerun()


def render_sources(srcs):
    with st.expander(f"Sources ({len(srcs)})"):
        for s in srcs:
            st.markdown(f"**[{s['n']}]** [{s['title']}]({s['url']}) · similarity {s['score']}")


def feedback_buttons(qid, i):
    c1, c2, _ = st.columns([1, 1, 10])
    if c1.button("👍", key=f"up{i}"):
        query_log.set_feedback(qid, 1)
        st.toast("Thanks for the feedback!")
    if c2.button("👎", key=f"down{i}"):
        query_log.set_feedback(qid, -1)
        st.toast("Thanks, this question will show up in the gaps report.")


def analytics_page():
    st.title("📊 Query analytics")
    df = query_log.load()
    if df.empty:
        st.info("No queries logged yet. Ask some questions in Chat, or run `python src/simulate_queries.py`.")
        return
    origins = sorted(df["origin"].dropna().unique())
    pick = st.multiselect("Traffic", origins, default=origins,
                          help="'simulated' rows come from simulate_queries.py (demo traffic, retrieval only)")
    df = df[df["origin"].isin(pick)]
    if df.empty:
        return
    if "simulated" in pick:
        st.caption("⚠️ Includes simulated demo traffic.")

    rated = df["feedback"].notna().sum()
    c = st.columns(4)
    c[0].metric("Total questions", len(df))
    c[1].metric("Answered", f"{df['answered'].mean():.0%}")
    c[2].metric("Avg. best-match similarity", f"{df['top_score'].mean():.2f}")
    c[3].metric("Thumbs-up rate", f"{(df['feedback'] == 1).sum() / rated:.0%}" if rated else "n/a",
                help=f"{rated} rated answers")

    tr = analytics.daily_trends(df)
    a, b = st.columns(2)
    fig = px.bar(tr, x="ts", y="queries", title="Questions per day", color_discrete_sequence=[PRIMARY])
    fig.update_layout(**LAYOUT, xaxis_title=None, yaxis_title=None, bargap=0.3)
    fig.update_traces(hovertemplate="%{x|%d %b}: %{y} questions<extra></extra>")
    a.plotly_chart(fig, width="stretch")
    fig = px.line(tr, x="ts", y="answered_rate", title="Share of questions answered", markers=True,
                  color_discrete_sequence=[PRIMARY])
    fig.update_layout(**LAYOUT, xaxis_title=None, yaxis_title=None, yaxis_tickformat=".0%", yaxis_range=[0, 1.05])
    fig.update_traces(line_width=2, marker_size=8, hovertemplate="%{x|%d %b}: %{y:.0%}<extra></extra>")
    b.plotly_chart(fig, width="stretch")

    st.subheader("What are students asking about? (topic clusters)")
    r = retriever()
    clusters, info = analytics.cluster_questions(df["question"].tolist(), r.embed)
    st.caption(f"KMeans on sentence embeddings; k = {info['k']} chosen by silhouette score "
               f"({', '.join(f'k={k}: {v:.2f}' for k, v in info['silhouette'].items())}). "
               "Topic names are top c-TF-IDF terms.")
    counts = (clusters.groupby("topic")["times_asked"].sum().sort_values(ascending=False)
              .rename("questions").reset_index())
    a, b = st.columns([2, 3])
    fig = px.bar(counts.sort_values("questions"), x="questions", y="topic", orientation="h",
                 title="Questions per topic", color_discrete_sequence=[PRIMARY])
    fig.update_layout(**LAYOUT, xaxis_title=None, yaxis_title=None)
    fig.update_traces(hovertemplate="%{y}: %{x}<extra></extra>")
    a.plotly_chart(fig, width="stretch")
    if "x" in clusters:
        order = counts["topic"].tolist()
        fig = px.scatter(clusters, x="x", y="y", color="topic", size="times_asked", size_max=22,
                         hover_data={"question": True, "times_asked": True, "x": False, "y": False},
                         title="Question map (PCA of embeddings)", category_orders={"topic": order},
                         color_discrete_sequence=SERIES)
        fig.update_traces(marker=dict(sizemin=8, line=dict(width=2, color="white")))
        fig.update_layout(**LAYOUT, xaxis_title=None, yaxis_title=None, legend_title=None)
        fig.update_xaxes(showticklabels=False)
        fig.update_yaxes(showticklabels=False)
        b.plotly_chart(fig, width="stretch")
    with st.expander("Questions by topic (table)"):
        st.dataframe(clusters[["topic", "question", "times_asked"]].sort_values(["topic", "times_asked"], ascending=[True, False]), width="stretch", hide_index=True)

    st.subheader("Unanswered questions (content gaps)")
    st.caption("Questions the assistant could not answer from the website, or that users rated 👎.")
    st.dataframe(analytics.unanswered(df), width="stretch", hide_index=True)

    st.subheader("Most cited ITU pages")
    st.dataframe(analytics.top_sources(df), width="stretch", hide_index=True,
                 column_config={"url": st.column_config.LinkColumn()})
    st.download_button("Download query log (CSV)", df.to_csv(index=False), "query_log.csv")


def eval_page():
    st.title("🧪 Evaluation")
    p = ROOT / "eval" / "summary.json"
    if not p.exists():
        st.info("Run `python src/evaluate.py` (add `--answers` to also score Claude's answers).")
        return
    s = json.loads(p.read_text())
    st.write(f"Test set: **{s['n_questions']} questions** ({s.get('n_in_scope', '?')} answerable from the site, the rest out of scope), k = {s['k']}")
    ret = pd.DataFrame(s["retrieval"]).T.reset_index().rename(columns={"index": "retriever"})
    long = ret.melt(id_vars="retriever", var_name="metric", value_name="score")
    fig = px.bar(long, x="metric", y="score", color="retriever", barmode="group", text_auto=".2f",
                 title="Retrieval quality: keyword vs. embeddings vs. hybrid", color_discrete_sequence=SERIES,
                 category_orders={"retriever": ["tfidf_baseline", "embeddings_faiss", "hybrid_rrf"]})
    fig.update_layout(**LAYOUT, xaxis_title=None, yaxis_title=None, yaxis_range=[0, 1.05], legend_title=None,
                      bargap=0.25, bargroupgap=0.1)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(ret, hide_index=True)
    if "answers" in s:
        st.subheader("Answer quality")
        cols = st.columns(len(s["answers"]))
        for col, (k, v) in zip(cols, s["answers"].items()):
            col.metric(k.replace("_", " "), v if v is None or k.endswith("_s") else f"{v:.0%}")
    rp = ROOT / "eval" / "results_retrieval.csv"
    if rp.exists():
        with st.expander("Per-question retrieval results"):
            st.dataframe(pd.read_csv(rp), hide_index=True, width="stretch")
    ap = ROOT / "eval" / "results_answers.csv"
    if ap.exists():
        with st.expander("Per-question answers"):
            st.dataframe(pd.read_csv(ap), hide_index=True, width="stretch")


page = st.sidebar.radio("Go to", ["💬 Chat", "📊 Analytics", "🧪 Evaluation"])
st.sidebar.markdown("---\nData: public pages of [itu.edu.pk](https://itu.edu.pk), crawled politely. "
                    "Not an official ITU service.")
{"💬 Chat": chat_page, "📊 Analytics": analytics_page, "🧪 Evaluation": eval_page}[page]()
