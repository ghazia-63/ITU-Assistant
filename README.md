# ITU Campus Assistant

An AI-powered question-answering assistant for the **Information Technology University (ITU), Lahore**, built on
the public website [itu.edu.pk](https://itu.edu.pk), with a data-science layer that analyses what students ask.

* **Chat** – ask questions in plain English and get answers with numbered citations that link to the ITU pages they come from.
* **Analytics** – query trends, topic clusters of student questions, unanswered questions (content gaps) and the most-cited pages.
* **Evaluation** – a labelled test set that measures retrieval quality (Hit@k, Precision@k, MRR) and, optionally, answer accuracy.

> Not an official ITU service. Only public pages were used. Pages that list named individuals (merit lists, results,
> candidate lists) were deliberately excluded.

---

## 1. Setup

Requires Python 3.10+.

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Claude API credentials: keep them in the environment, never in code or git
export ANTHROPIC_API_KEY=...         # Windows PowerShell: $env:ANTHROPIC_API_KEY="..."
```

You can get an API key at <https://platform.claude.com/> (Settings → API keys). `.env` is git-ignored; `.env.example`
lists the optional settings.

The repository already contains the crawled data (`data/pages.jsonl`) and the search index (`data/index/`), so you can
go straight to running the app:

```bash
streamlit run app/streamlit_app.py
```

### Rebuilding from scratch (optional)

```bash
python src/crawler.py          # ~15–20 min: polite crawl, 1 request/second
python src/ingest.py           # chunk + embed + build FAISS index (~1 min on CPU)
python src/evaluate.py         # retrieval evaluation (free, no API key needed)
python src/evaluate.py --answers   # also scores Claude's answers (uses API credits)
python src/simulate_queries.py # optional: demo traffic for the dashboard (marked "simulated")
```

The first run downloads the embedding model (`all-MiniLM-L6-v2`, ~90 MB) from Hugging Face.

---

## 2. Architecture

```
            ┌───────────────────────── offline ─────────────────────────┐
 itu.edu.pk │ crawler.py               ingest.py                          │
 sitemaps ──┼─► robots.txt check ─► clean HTML ─► chunk (180 words,      │
            │   1 req/s, PII filter   pages.jsonl   40 overlap) ─► embed  │
            │                                       (MiniLM-L6, 384-d)    │
            │                                       ─► FAISS + TF-IDF     │
            └─────────────────────────────────────────────────────────────┘
            ┌───────────────────────── online ──────────────────────────┐
  student ──┼─► Streamlit chat ─► rag.py: hybrid search (dense + TF-IDF, │
            │                     reciprocal rank fusion, top 6 chunks,  │
            │                     max 2 per page) ─► Claude (streamed)   │
            │                     ─► answer with [n] citations + sources │
            │                          │                                 │
            │                          ▼                                 │
            │                   query_log.py (SQLite): question, score,  │
            │                   answered?, sources, latency, 👍/👎        │
            │                          │                                 │
            │                          ▼                                 │
            │    analytics.py: trends · KMeans topics · content gaps     │
            └─────────────────────────────────────────────────────────────┘
```

| File | Role |
|---|---|
| `src/crawler.py` | Reads `robots.txt`, collects URLs from the public XML sitemaps, fetches at 1 req/s with a clear User-Agent, strips navigation/footer, saves text + URL. Logs every skipped/failed URL to `data/failed.csv`. |
| `src/ingest.py` | Line-aware sliding-window chunking, removes boilerplate chunks repeated across pages, embeds with sentence-transformers, builds a FAISS inner-product index (cosine on normalised vectors). |
| `src/rag.py` | Hybrid retrieval and answer generation. Claude is told to answer only from the numbered sources, cite them as `[n]`, and reply `NOT_FOUND:` when the sources don't contain the answer. |
| `src/query_log.py` | SQLite log of every question (and an `origin` column separating real from simulated traffic). |
| `src/analytics.py` | Topic modelling (sentence embeddings → KMeans, k chosen by silhouette, labels from class-based TF-IDF), daily trends, unanswered-question report, most-cited pages. |
| `src/evaluate.py` | Retrieval and answer evaluation on `eval/test_questions.json`. |
| `app/streamlit_app.py` | Chat, Analytics and Evaluation pages. |

**Settings** (environment variables, see `src/config.py`): `CLAUDE_MODEL` (default `claude-opus-5-5`), `EMBED_MODEL`,
`TOP_K` (6), `MIN_SCORE` (0.35, the similarity below which a question counts as unanswered), `CHUNK_WORDS`, `CHUNK_OVERLAP`.
Claude is called with low effort (short factual Q&A) and the server-side refusal fallback enabled. To cut cost for a
demo you can set `CLAUDE_MODEL=claude-haiku-5-5`.

---

## 3. Data collection

| | Count |
|---|---|
| URLs discovered from sitemaps (pages, faculty, posts, latest 150 news, latest 60 events) | 769 |
| Pages saved and indexed | **511** |
| Chunks in the index | **1,728** |
| Skipped on purpose: merit lists / results / candidate lists (personal data) | 210 + 5 removed after review |
| Too little text after cleaning (image galleries, embedded PDFs, empty templates) | 39 |
| Could not be fetched: HTTP 404 | 3 (`/library/`, `/fm-radio/`, `/deadline-and-schedule/`) |
| Could not be fetched: network error | 1 (`/quality/accreditation-nocs/`) |

`robots.txt` allows all crawling (`Disallow:` is empty). Press clippings (794 copies of newspaper articles) and older news
were left out to keep the corpus focused on campus information. The full list of skipped URLs and reasons is in
`data/failed.csv`. Note that some pages put key content (e.g. the fee amounts on `/admissions/fee-structure/`) inside
images, tabs or PDFs that the crawler does not read, so the assistant may answer "not found" for those.

---

## 4. Results

### Retrieval (k = 5, 25 answerable questions + 4 out-of-scope)

| Retriever | Hit@5 | Precision@5 | MRR |
|---|---|---|---|
| TF-IDF keyword baseline | 0.92 | 0.33 | 0.69 |
| Sentence embeddings (FAISS) | 0.88 | 0.37 | 0.78 |
| **Hybrid (reciprocal rank fusion)** – used by the chatbot | **1.00** | **0.41** | **0.88** |

The two single retrievers fail on different questions. Keywords miss paraphrases ("What is the law that established ITU?"
does not share words with "ITU Act"), while embeddings miss exact-term lookups ("accreditation bodies", "vice chancellor").
Fusing their rankings fixes both, so every answerable test question gets at least one relevant page in the top 5.
Precision@5 is modest by design: the retriever returns up to 2 chunks per page so the answer can draw on several pages,
and only one or two pages are labelled relevant for most questions.

### Answers

Run `python src/evaluate.py --answers` with an API key. It reports, per question, whether the answer contains the expected
key facts (keyword recall ≥ 50 % counts as correct), whether it cites a source, and whether out-of-scope questions
("weather in Karachi") are correctly declined. Results are written to `eval/results_answers.csv` and appear on the
Evaluation page. *(These numbers are not included here because they were not run while building the project.)*

---

## 5. Report section (for the project write-up)

**Problem.** Information for prospective and current ITU students is spread over hundreds of web pages: admissions,
programs, policies, labs, faculty profiles and news. Finding a specific answer (refund rules, hostel eligibility, which
accreditation bodies apply) takes time, and the university has no view of which questions students cannot answer.

**Approach.** We built a retrieval-augmented generation (RAG) assistant. A polite crawler collected 511 public pages
(robots.txt respected, 1 request/second, pages listing named individuals excluded). Pages were cleaned, split into 1,728
overlapping chunks and embedded with the `all-MiniLM-L6-v2` sentence-transformer into a FAISS index. At question time a
hybrid retriever combines dense (semantic) and TF-IDF (keyword) rankings with reciprocal rank fusion, and Claude writes
an answer grounded only in the retrieved chunks, citing each fact with a link to its source page. When the sources do
not contain the answer the model says so instead of guessing, which keeps hallucinations visible and measurable.

**Data-science component.**
1. *Query logging*: every question is stored with its best retrieval similarity, answered/unanswered flag, cited
   sources, latency, token usage and user feedback.
2. *Topic modelling*: distinct questions are embedded and clustered with KMeans; the number of clusters is chosen by
   silhouette score, and each cluster is named by its top class-based TF-IDF terms (the BERTopic idea). A 2-D PCA map
   shows how topics relate.
3. *Dashboard*: questions per day, share answered over time, topic sizes, a ranked list of unanswered questions
   (content gaps the university could fill) and the most-cited pages.
4. *Evaluation*: a labelled set of 29 questions (25 answerable, 4 out-of-scope) measures Hit@k, Precision@k and MRR
   for three retrievers, plus answer accuracy, citation rate and abstention accuracy for the full system.

**Findings.** Hybrid retrieval outperformed both single methods (Hit@5 1.00 vs 0.92/0.88; MRR 0.88 vs 0.69/0.78),
showing that semantic and keyword search make complementary errors on university content full of acronyms (HEC, PEC,
ORIC) and proper names. On simulated traffic, the gap report surfaced questions the site does not answer in text
(dress code, transport, library timings), which is the kind of insight the analytics are meant to provide.

**Limitations and future work.** The test set is small and was written by the developers after seeing the site, so
scores are optimistic; a larger set collected from real students would be more reliable. Content inside images and PDFs
(fee tables, notices) is not indexed; adding PDF text extraction and OCR is the main next step. The site changes over
time, so the crawl should be re-run each semester. The dashboard screenshots in this repo use simulated traffic, which
is clearly marked and can be filtered out.

**Ethics.** Only public pages were used, with robots.txt respected and a low request rate. Pages that list named
applicants or students were excluded. The query log stores question text only, with no names, emails or IP addresses.
API keys live in environment variables and are never committed.
