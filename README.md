# ITU Campus Assistant

An AI-powered question-answering assistant for the **Information Technology University (ITU), Lahore**, built on
the public website [itu.edu.pk](https://itu.edu.pk), with a data-science layer that analyses what students ask.

**No API key needed.** Everything runs on your own computer: answers are written by a small open language model
(Qwen2.5-1.5B-Instruct, Apache-2.0) on the CPU, with an instant extractive mode that needs no language model at all.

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
```

That is all: there is **no API key, account or paid service**. The first time you ask a question in "Local LLM" mode
the app downloads the answer model from Hugging Face (~3 GB, once) and then works offline. It needs about 8 GB of RAM
and answers in roughly 15–25 seconds on a 4-core laptop CPU. On a weaker machine, pick **Extractive** in the sidebar
(instant, no model download) or set `LOCAL_MODEL=Qwen/Qwen2.5-0.5B-Instruct` for a ~1 GB model.

Tip: to save disk space you can install the CPU-only PyTorch first:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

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
python src/evaluate.py --answers   # also scores the answers of both generators (offline, ~15 min on CPU)
python src/simulate_queries.py # optional: demo traffic for the dashboard (marked "simulated")
```

The first run downloads the embedding model (`all-MiniLM-L6-v2`, ~90 MB) from Hugging Face. Behind a slow or
restricted network, `export HF_HUB_DISABLE_XET=1` makes the model download use plain HTTPS.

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
            │                     max 2 per page) ─► local LLM (streamed)│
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
| `src/rag.py` | Hybrid retrieval and offline answer generation. **Local LLM**: Qwen2.5-1.5B-Instruct via `transformers` (greedy decoding, streamed) is told to answer only from the numbered sources, cite them as `[n]`, and reply `NOT_FOUND:` when they don't contain the answer; answer sentences the model leaves uncited get the most similar source attached (post-hoc citation attribution). **Extractive**: ranks the sentences of the retrieved chunks by 0.7 × embedding similarity + 0.3 × keyword overlap and returns the top 4 with citations. Questions whose best match is below `MIN_SCORE` are declined before any generation. If the local model can't load, the app falls back to extractive automatically. |
| `src/query_log.py` | SQLite log of every question (and an `origin` column separating real from simulated traffic). |
| `src/analytics.py` | Topic modelling (sentence embeddings → KMeans, k chosen by silhouette, labels from class-based TF-IDF), daily trends, unanswered-question report, most-cited pages. |
| `src/evaluate.py` | Retrieval and answer evaluation on `eval/test_questions.json`. |
| `app/streamlit_app.py` | Chat, Analytics and Evaluation pages. |

**Settings** (environment variables, see `src/config.py` and `.env.example`): `GENERATOR` (`local` or `extractive`),
`LOCAL_MODEL` (default `Qwen/Qwen2.5-1.5B-Instruct`; any Hugging Face chat model works), `MAX_NEW_TOKENS` (256),
`EMBED_MODEL`, `TOP_K` (6), `MIN_SCORE` (0.35, the similarity below which a question counts as unanswered),
`CHUNK_WORDS`, `CHUNK_OVERLAP`. The answer engine can also be switched live in the app's sidebar.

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

Measured offline with `python src/evaluate.py --answers` on a 4-core CPU with no GPU (per-question answers are in
`eval/results_answers.csv`). An answer counts as correct when it contains at least half of the expected key facts;
out-of-scope questions ("weather in Karachi", "admission deadline for Harvard") count as correct when declined.

| Answer engine | Answer accuracy (25 in-scope) | Keyword recall | Answers with citations | Correctly declined (4 out-of-scope) | Time per answer |
|---|---|---|---|---|---|
| **Local LLM** (Qwen2.5-1.5B-Instruct, CPU) – default | 72 % | 0.71 | 100 % | **4 / 4** | ~29 s |
| Extractive (no LLM) | **80 %** | 0.77 | 100 % | 2 / 4 | 0.2 s |

The two engines trade off in an instructive way. The extractive engine copies sentences verbatim, so it never invents
anything and scores slightly higher on keyword accuracy, but its answers are clumsy (raw lists and menu text) and it
cannot tell that "admission deadline for Harvard" is out of scope when ITU pages also mention admission deadlines.
The local LLM writes readable answers and declined every out-of-scope question, but a 1.5B-parameter model makes real
mistakes: it once named the wrong vice chancellor (a fact from its own training data rather than the sources), and it
sometimes paraphrases away the exact fact the metric looks for ("full refund" instead of "100%"), so keyword scoring
slightly understates it. The extractive threshold `EXTRACTIVE_MIN_SIM` (0.5) was set after looking at this test set,
so its abstention score is optimistic. A larger local model (e.g. `LOCAL_MODEL=Qwen/Qwen2.5-3B-Instruct`) should be more
accurate at roughly twice the latency.

---

## 5. Report section (for the project write-up)

**Problem.** Information for prospective and current ITU students is spread over hundreds of web pages: admissions,
programs, policies, labs, faculty profiles and news. Finding a specific answer (refund rules, hostel eligibility, which
accreditation bodies apply) takes time, and the university has no view of which questions students cannot answer.

**Approach.** We built a retrieval-augmented generation (RAG) assistant. A polite crawler collected 511 public pages
(robots.txt respected, 1 request/second, pages listing named individuals excluded). Pages were cleaned, split into 1,728
overlapping chunks and embedded with the `all-MiniLM-L6-v2` sentence-transformer into a FAISS index. At question time a
hybrid retriever combines dense (semantic) and TF-IDF (keyword) rankings with reciprocal rank fusion, and a small open
language model (Qwen2.5-1.5B-Instruct) running locally on the CPU writes an answer grounded only in the retrieved chunks, citing each fact with a link to its source page. When the sources do
not contain the answer the model says so instead of guessing, which keeps hallucinations visible and measurable.

**Data-science component.**
1. *Query logging*: every question is stored with its best retrieval similarity, answered/unanswered flag, cited
   sources, latency, token counts and user feedback.
2. *Topic modelling*: distinct questions are embedded and clustered with KMeans; the number of clusters is chosen by
   silhouette score, and each cluster is named by its top class-based TF-IDF terms (the BERTopic idea). A 2-D PCA map
   shows how topics relate.
3. *Dashboard*: questions per day, share answered over time, topic sizes, a ranked list of unanswered questions
   (content gaps the university could fill) and the most-cited pages.
4. *Evaluation*: a labelled set of 29 questions (25 answerable, 4 out-of-scope) measures Hit@k, Precision@k and MRR
   for three retrievers, plus answer accuracy, citation rate and abstention accuracy for the full system.

**Findings.** Without any paid API, the local 1.5B model answered 72 % of in-scope test questions correctly with a
citation on every answer and declined all out-of-scope questions; a no-LLM extractive baseline reached 80 % accuracy
but declined only half of the out-of-scope questions. Hybrid retrieval outperformed both single methods (Hit@5 1.00 vs 0.92/0.88; MRR 0.88 vs 0.69/0.78),
showing that semantic and keyword search make complementary errors on university content full of acronyms (HEC, PEC,
ORIC) and proper names. On simulated traffic, the gap report surfaced questions the site does not answer in text
(dress code, transport, library timings), which is the kind of insight the analytics are meant to provide.

**Limitations and future work.** The small local model is slow on a CPU (~29 s per answer) and can occasionally
state facts that are not in its sources; a GPU or a quantised model through llama.cpp/Ollama would make it faster. The test set is small and was written by the developers after seeing the site, so
scores are optimistic; a larger set collected from real students would be more reliable. Content inside images and PDFs
(fee tables, notices) is not indexed; adding PDF text extraction and OCR is the main next step. The site changes over
time, so the crawl should be re-run each semester. The dashboard screenshots in this repo use simulated traffic, which
is clearly marked and can be filtered out.

**Ethics.** Only public pages were used, with robots.txt respected and a low request rate. Pages that list named
applicants or students were excluded. The query log stores question text only, with no names, emails or IP addresses.
No API keys or external AI services are used, so questions never leave the computer running the app.
