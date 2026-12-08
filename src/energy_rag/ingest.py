"""Download and clean the source pages listed in data/sources.csv.

Polite by design: checks robots.txt, sends a clear User-Agent, waits between
requests and caches raw HTML so a page is fetched only once.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from urllib import robotparser
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

USER_AGENT = "energy-rag-demo/0.1 (portfolio project; respects robots.txt)"
DELAY_SECONDS = 1.5
DROP_TAGS = ["script", "style", "noscript", "nav", "header", "footer", "form", "aside", "iframe"]


@dataclass
class Section:
    heading: str
    text: str


@dataclass
class Document:
    doc_id: str
    url: str
    title: str
    topic: str
    retrieved_at: str
    sections: list[Section] = field(default_factory=list)

    @property
    def word_count(self) -> int:
        return sum(len(s.text.split()) for s in self.sections)


def read_sources(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return [row for row in csv.DictReader(f) if row.get("url", "").strip()]


def doc_id_for(url: str) -> str:
    return hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]


def _robots_for(url: str, cache: dict[str, robotparser.RobotFileParser]) -> robotparser.RobotFileParser:
    host = urlparse(url).netloc
    if host not in cache:
        rp = robotparser.RobotFileParser()
        rp.set_url(f"https://{host}/robots.txt")
        rp.read()
        cache[host] = rp
    return cache[host]


def fetch_html(url: str, raw_dir: Path, robots_cache: dict) -> str | None:
    """Return the page HTML, from cache if we already have it."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    cached = raw_dir / f"{doc_id_for(url)}.html"
    if cached.exists():
        return cached.read_text(encoding="utf-8")
    if not _robots_for(url, robots_cache).can_fetch(USER_AGENT, url):
        print(f"  skip (robots.txt): {url}")
        return None
    resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=30)
    if resp.status_code != 200:
        print(f"  skip (HTTP {resp.status_code}): {url}")
        return None
    cached.write_text(resp.text, encoding="utf-8")
    time.sleep(DELAY_SECONDS)
    return resp.text


def _clean(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return re.sub(r"\s+([,.;:!?)])", r"\1", text).strip()  # "cell ," -> "cell,"


def _main_container(soup: BeautifulSoup):
    """Find the element holding the article body (checked on the live EIA pages, Dec 2026)."""
    for selector in ["main", "article", "#main-content", "#content", "div.main_col", "div.l-content"]:
        node = soup.select_one(selector)
        if node and len(node.get_text(" ", strip=True).split()) > 100:
            return node
    # Fallback: the element with the most paragraph text.
    best, best_len = soup.body or soup, 0
    for node in soup.find_all(["div", "section"]):
        n = sum(len(p.get_text(" ", strip=True)) for p in node.find_all("p", recursive=False))
        if n > best_len:
            best, best_len = node, n
    return best


def parse_html(html: str, url: str, topic: str) -> Document:
    soup = BeautifulSoup(html, "html.parser")
    title = _clean(soup.title.get_text()) if soup.title else url
    title = re.sub(r"\s*[-|]\s*U\.S\. Energy Information Administration.*$", "", title)
    root = _main_container(soup)
    for tag in root.find_all(DROP_TAGS):
        tag.decompose()

    sections: list[Section] = []
    heading, buf = title, []
    for node in root.find_all(["h1", "h2", "h3", "p", "li"]):
        text = _clean(node.get_text(" ", strip=True))
        if not text:
            continue
        if node.name in {"h1", "h2", "h3"}:
            if buf:
                sections.append(Section(heading, " ".join(buf)))
            heading, buf = text, []
        else:
            buf.append(text)
    if buf:
        sections.append(Section(heading, " ".join(buf)))

    return Document(
        doc_id=doc_id_for(url),
        url=url,
        title=title,
        topic=topic,
        retrieved_at=datetime.now(timezone.utc).date().isoformat(),
        sections=sections,
    )


def run_ingest(sources_csv: Path, raw_dir: Path, docs_path: Path, min_words: int = 80) -> list[Document]:
    docs: list[Document] = []
    robots_cache: dict = {}
    for row in read_sources(sources_csv):
        url, topic = row["url"].strip(), row.get("topic", "general").strip()
        html = fetch_html(url, raw_dir, robots_cache)
        if html is None:
            continue
        doc = parse_html(html, url, topic)
        if doc.word_count < min_words:
            print(f"  skip (only {doc.word_count} words): {url}")
            continue
        docs.append(doc)
        print(f"  ok  {doc.word_count:>5} words  {doc.title}")

    docs_path.parent.mkdir(parents=True, exist_ok=True)
    with docs_path.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(asdict(d), ensure_ascii=False) + "\n")
    print(f"Wrote {len(docs)} documents to {docs_path}")
    return docs


def load_docs(docs_path: Path) -> list[Document]:
    docs = []
    with docs_path.open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            d["sections"] = [Section(**s) for s in d["sections"]]
            docs.append(Document(**d))
    return docs
