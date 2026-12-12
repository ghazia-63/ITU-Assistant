"""Generate DEMO traffic for the analytics dashboard (retrieval only, no answer generation).

Every row is stored with origin='simulated' so it is never mixed up with real user data.
'answered' is approximated as best-match similarity >= MIN_SCORE. Timestamps are spread over
the last 14 days. Delete data/query_log.sqlite to start clean.
"""
import random
from datetime import datetime, timedelta, timezone

import query_log
from config import MIN_SCORE
from rag import Answer, get_retriever

QUESTIONS = [
    "What undergraduate programs does ITU offer?", "Does ITU offer BS Computer Science?",
    "Is there a BS in Electrical Engineering?", "What MS programs are available?",
    "Does ITU have a PhD in computer science?", "Is there a data science degree?",
    "How do I apply for undergraduate admission?", "When is the admission test?",
    "What are the eligibility criteria for BS programs?", "How much is the tuition fee per semester?",
    "Are there scholarships or financial aid?", "Is need-based scholarship available?",
    "Where is ITU located?", "What is the address of the ITU campus?", "How can I contact the admissions office?",
    "Who is the vice chancellor of ITU?", "Who are the faculty in the computer science department?",
    "Which professors work on machine learning?", "Who teaches algorithms at ITU?",
    "What research labs does ITU have?", "Tell me about the scientometrics lab",
    "What does the Innovations for Poverty Alleviation Lab do?", "Is there a robotics lab?",
    "What is ITU's vision and mission?", "When was ITU established?", "What is the ITU Act?",
    "Does ITU have a library?", "What are the library timings?", "What is the Quality Enhancement Cell?",
    "Which accreditation bodies is ITU accredited by?", "Does ITU offer short courses?",
    "Are there professional courses in cloud computing?", "What is the Kamyab Jawan program at ITU?",
    "What are the important dates this semester?", "Is there an open house?",
    "What events are happening at ITU?", "What is the latest news from ITU?",
    "Does ITU have MoUs with other universities?", "Does ITU offer hostel accommodation?",
    "Is there transport for students?", "What sports facilities are on campus?",
    "Can international students apply?", "Is there a cafeteria on campus?",
    "Does ITU offer an MBA?", "What is the MS Development Studies program?",
    "What engineering labs are available?", "How do I pay the admission fee?",
    "What is the admission process and payment method?", "Does ITU have evening classes?",
    "What is the refund policy for fees?", "What is the dress code?", "Is there a medical center on campus?",
    "Does ITU have a career services office?", "What societies and clubs can students join?",
    "Can I transfer credits from another university?", "What is the grading policy?",
]


def main(n_events: int = 220, seed: int = 7):
    random.seed(seed)
    r = get_retriever()
    now = datetime.now(timezone.utc)
    weights = [random.paretovariate(1.2) for _ in QUESTIONS]  # some questions are much more popular
    cache = {}
    for _ in range(n_events):
        q = random.choices(QUESTIONS, weights)[0]
        if q not in cache:
            cache[q] = r.search(q)
        hits = cache[q]
        top = hits[0].score if hits else 0
        ans = Answer(q, "(simulated - retrieval only, no answer generated)", hits, top, top >= MIN_SCORE, 0.0)
        ts = now - timedelta(days=random.random() * 14)
        qid = query_log.log(ans, origin="simulated", ts=ts.isoformat())
        if random.random() < 0.3:
            query_log.set_feedback(qid, 1 if top >= MIN_SCORE + 0.1 else -1)
    print(f"logged {n_events} simulated queries")


if __name__ == "__main__":
    main()
