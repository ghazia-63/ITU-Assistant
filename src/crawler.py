"""Polite crawler for the public ITU website (https://itu.edu.pk).

- Reads robots.txt and honours it (urllib.robotparser).
- Discovers pages from the site's public XML sitemaps (no link-chasing into logins/forms).
- Rate limited (default 1 request / second), identifies itself with a clear User-Agent.
- Skips pages that list individual applicants/students (merit lists, results) to avoid personal data.
- Saves cleaned text + source URL + title to data/pages.jsonl, and failures to data/failed.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import time
import urllib.robotparser
from pathlib import Path

import requests
from bs4 import BeautifulSoup

BASE = "https://itu.edu.pk"
UA = "ITU-Campus-Assistant/1.0 (student data-science project; polite crawler)"
# Sitemaps worth indexing for a campus assistant. Press clippings are mostly copies of
# external newspaper articles, so they are left out.
DEFAULT_SITEMAPS = {
    "page": None,          # all static pages
    "faculty-itu": None,   # faculty profiles (public, professional info)
    "post": None,
    "itu-latest-news": 150,  # most recent N news items
    "up-events": 60,
}
# Patterns for pages that list private individuals (applicants, results) - skipped on purpose.
EXCLUDE = re.compile(r"merit-list|result|candidates|list-of-|graduates-in|shortlist|waiting-list|wp-login|/wp-admin|\.pdf$", re.I)

DATA = Path(__file__).resolve().parent.parent / "data"


def get(session: requests.Session, url: str) -> requests.Response:
    return session.get(url, timeout=30, headers={"User-Agent": UA})


def sitemap_urls(session, name: str, limit: int | None) -> list[str]:
    r = get(session, f"{BASE}/{name}-sitemap.xml")
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "xml")
    entries = []
    for u in soup.find_all("url"):
        loc = u.find("loc").text.strip()
        lastmod = u.find("lastmod").text.strip() if u.find("lastmod") else ""
        entries.append((lastmod, loc))
    if limit:  # keep the most recently modified
        entries.sort(reverse=True)
        entries = entries[:limit]
    return [loc for _, loc in entries]


def clean_html(html: str) -> tuple[str, str]:
    soup = BeautifulSoup(html, "lxml")
    title = (soup.title.text if soup.title else "").split("|")[0].split(" - Information Technology")[0].strip(" -|")
    for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "form", "iframe", "svg"]):
        tag.decompose()
    # Avada/WordPress chrome
    for sel in ["#side-header", ".fusion-footer", ".fusion-header-wrapper", ".fusion-secondary-header",
                "#sliders-container", ".fusion-sliding-bar", ".to-top-container", ".fusion-page-title-bar"]:
        for t in soup.select(sel):
            t.decompose()
    main = soup.select_one("main") or soup.select_one("#content") or soup.body or soup
    lines = [re.sub(r"\s+", " ", l).strip() for l in main.get_text("\n").split("\n")]
    lines = [l for l in lines if len(l) > 1 and l != "ituadmin" and not re.fullmatch(r"\d{4}-\d\d-\d\dT[\d:+]+", l)]
    # drop consecutive duplicates
    out = []
    for l in lines:
        if not out or out[-1] != l:
            out.append(l)
    return title, "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delay", type=float, default=1.0, help="seconds between requests")
    ap.add_argument("--max-pages", type=int, default=0, help="0 = no limit")
    args = ap.parse_args()

    DATA.mkdir(exist_ok=True)
    session = requests.Session()
    rp = urllib.robotparser.RobotFileParser()
    rp.set_url(f"{BASE}/robots.txt")
    rp.read()

    urls: list[tuple[str, str]] = []
    seen = set()
    for name, limit in DEFAULT_SITEMAPS.items():
        try:
            for u in sitemap_urls(session, name, limit):
                if u not in seen:
                    seen.add(u)
                    urls.append((name, u))
        except Exception as e:  # noqa: BLE001
            print(f"sitemap {name} failed: {e}")
        time.sleep(args.delay)
    print(f"{len(urls)} candidate URLs")

    out_path, fail_path = DATA / "pages.jsonl", DATA / "failed.csv"
    done = set()
    if out_path.exists():  # resume support
        done = {json.loads(l)["url"] for l in out_path.open(encoding="utf-8")}
    fails = []
    n = 0
    with out_path.open("a", encoding="utf-8") as fo:
        for section, url in urls:
            if args.max_pages and n >= args.max_pages:
                break
            if url in done:
                continue
            if EXCLUDE.search(url):
                fails.append((url, "skipped: may contain personal data / non-HTML"))
                continue
            if not rp.can_fetch(UA, url):
                fails.append((url, "disallowed by robots.txt"))
                continue
            try:
                r = get(session, url)
                if r.status_code != 200:
                    fails.append((url, f"HTTP {r.status_code}"))
                elif "text/html" not in r.headers.get("content-type", ""):
                    fails.append((url, "not HTML"))
                else:
                    title, text = clean_html(r.text)
                    if len(text) < 200:
                        fails.append((url, "too little text after cleaning"))
                    else:
                        fo.write(json.dumps({"url": url, "title": title, "section": section, "text": text},
                                            ensure_ascii=False) + "\n")
                        fo.flush()
                        n += 1
            except Exception as e:  # noqa: BLE001
                fails.append((url, f"error: {type(e).__name__}"))
            time.sleep(args.delay)
            if n and n % 50 == 0:
                print(f"saved {n}")
    with fail_path.open("w", newline="", encoding="utf-8") as ff:
        w = csv.writer(ff)
        w.writerow(["url", "reason"])
        w.writerows(fails)
    print(f"saved {n} pages, {len(fails)} skipped/failed -> {fail_path}")


if __name__ == "__main__":
    main()
