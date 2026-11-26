
"""
TruthLens - Optimized Evidence Retrieval

Features:
- Parallel web searches
- Reduced search timeout
- Trusted source filtering
- Evidence caching
- Optional RSS and Google Fact Check API
"""

import os
import re
import time

from concurrent.futures import ThreadPoolExecutor, wait
from threading import Lock
from collections import OrderedDict
from copy import deepcopy
from urllib.parse import urlparse


# ==========================================
# PERFORMANCE SETTINGS
# ==========================================

RETRIEVER_VERSION = "2026-11-24-r5"
API_TIMEOUT = (3, 8)
SEARCH_ROUND_LIMIT = 12
SEARCH_TIMEOUT = 5
CACHE_TTL = 600
CACHE_LIMIT = 256

_CACHE = OrderedDict()
_CACHE_LOCK = Lock()

_SEARCH_POOL = ThreadPoolExecutor(
    max_workers=4
)


# ==========================================
# TRUSTED DOMAINS
# ==========================================

TRUST = {
    # Official sources
    "isro.gov.in": (1.0, False),
    "nasa.gov": (1.0, False),
    "esa.int": (1.0, False),
    "pib.gov.in": (1.0, False),
    "rbi.org.in": (1.0, False),
    "who.int": (1.0, False),
    "mea.gov.in": (1.0, False),
    "pmindia.gov.in": (1.0, False),
    "eci.gov.in": (1.0, False),
    "mospi.gov.in": (1.0, False),
    "business-standard.com": (0.9, False),
    "news18.com": (0.8, False),
    "livemint.com": (0.9, False),
    "economictimes.indiatimes.com": (0.9, False),
    "moneycontrol.com": (0.8, False),
    "newindianexpress.com": (0.8, False),
    "britannica.com": (0.9, False),
    "si.edu": (0.9, False),
    "archives.gov": (1.0, False),
    "un.org": (1.0, False),
    "india.gov.in": (1.0, False),
    "factly.in": (1.0, True),

    # International news
    "reuters.com": (1.0, False),
    "apnews.com": (1.0, False),
    "bbc.com": (1.0, False),
    "bbc.co.uk": (1.0, False),
    "npr.org": (0.9, False),
    "theguardian.com": (0.9, False),
    "nytimes.com": (0.9, False),
    "washingtonpost.com": (0.9, False),
    "aljazeera.com": (0.9, False),
    "cnn.com": (0.8, False),

    # Indian news
    "thehindu.com": (0.9, False),
    "indianexpress.com": (0.9, False),
    "ndtv.com": (0.9, False),
    "hindustantimes.com": (0.9, False),
    "timesofindia.indiatimes.com": (0.8, False),
    "indiatoday.in": (0.8, False),

    # Fact-checkers
    "altnews.in": (1.0, True),
    "boomlive.in": (1.0, True),
    "newschecker.in": (1.0, True),
    "vishvasnews.com": (1.0, True),
    "snopes.com": (1.0, True),
    "politifact.com": (1.0, True),
    "factcheck.org": (1.0, True),
    "fullfact.org": (1.0, True),
    "factcheck.afp.com": (1.0, True),
}


# ==========================================
# RSS FEEDS
# ==========================================

RSS_FEEDS = [
    "https://feeds.bbci.co.uk/news/world/rss.xml",
    "https://feeds.bbci.co.uk/news/rss.xml",
    "https://www.thehindu.com/news/national/feeder/default.rss",
    "https://indianexpress.com/section/india/feed/",
    "https://www.aljazeera.com/xml/rss/all.xml",
    "https://www.theguardian.com/world/rss",
]


# ==========================================
# FACT CHECK RATINGS
# ==========================================

def classify_rating(text):

    rating = re.sub(
        r"\s+",
        " ",
        str(text or "").lower()
    ).strip()

    if not rating:
        return "mixed"

    mixed = {
        "half true",
        "half false",
        "partly true",
        "partly false",
        "partially true",
        "partially false",
        "mixed",
        "unproven",
        "mostly true",
        "mostly false",
        "misleading",
        "needs context",
        "out of context",
        "satire",
    }

    false = {
        "false",
        "fake",
        "hoax",
        "fabricated",
        "baseless",
        "pants on fire",
        "pants-fire",
    }

    true = {
        "true",
        "accurate",
        "correct",
        "confirmed",
    }

    if rating in mixed:
        return "mixed"

    if rating in false:
        return "false"

    if rating in true:
        return "true"

    return "mixed"


# ==========================================
# DOMAIN TRUST
# ==========================================

def lookup_trust(url):

    try:
        parsed = urlparse(url or "")
        if parsed.scheme not in {"http", "https"} or parsed.username or parsed.password:
            return "", 0.0, False
        host = (parsed.hostname or "").lower().rstrip(".")
    except (ValueError, TypeError):
        return "", 0.0, False

    if host.startswith("www."):
        host = host[4:]

    domains = sorted(
        TRUST.items(),
        key=lambda item: len(item[0]),
        reverse=True
    )

    for domain, (weight, factchecker) in domains:

        if (
            host == domain
            or host.endswith("." + domain)
        ):
            return domain, weight, factchecker

    return host, 0.0, False


# ==========================================
# EVIDENCE FORMAT
# ==========================================

def _item(
    title,
    url,
    snippet,
    kind,
    rating=None
):

    domain, weight, factchecker = lookup_trust(
        url
    )

    return {
        "title": title or "",
        "url": url or "",
        "snippet": snippet or "",
        "kind": kind,
        "domain": domain,
        "trusted": weight > 0,
        "trust": weight,
        "is_factchecker": factchecker,
        "rating": rating,
    }


# ==========================================
# OPTIMIZED QUERY GENERATION
# ==========================================

def build_queries(claim):
    original = " ".join(str(claim).split()[:35])
    if not original:
        return []
    months = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    topic = re.sub(rf"\b{months}\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+\d{{4}})?\b", "", original, flags=re.I)
    topic = re.sub(rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+{months}(?:,?\s+\d{{4}})?\b", "", topic, flags=re.I)
    topic = re.sub(r"\b\d{4}-\d{2}-\d{2}\b|\b(?:19|20)\d{2}\b", "", topic)
    topic = re.sub(r"\b(?:on|in|at)\s*[.,]?\s*$", "", topic, flags=re.I)
    topic = " ".join(topic.split()).strip(" ,.") or original
    domains = [(r"isro|chandrayaan|gaganyaan|mangalyaan", "isro.gov.in"),
               (r"nasa|apollo|artemis", "nasa.gov"),
               (r"reserve bank|\brbi\b", "rbi.org.in"),
               (r"world health organization|\bwho\b", "who.int")]
    domain = next((d for p,d in domains if re.search(p, original, re.I)), None)
    return list(dict.fromkeys([original, topic] + ([f"{topic} site:{domain}"] if domain else [])))


def _normalize_rows(rows, provider, kind="web"):
    results = []
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        url = row.get("href") or row.get("url")
        if not isinstance(url, str) or not url:
            continue
        item = _item(row.get("title"), url,
                     row.get("content") or row.get("body") or row.get("description"), kind)
        if not item["trusted"]:
            continue
        item["date"] = row.get("published_date") or row.get("date")
        item["search_provider"] = provider
        results.append(item)
    return results


def _search_one(query, max_results, kind="web", backend="duckduckgo"):
    # Explicit engines; do not request the failing Yahoo backend.
    try:
        from ddgs import DDGS
        print(f"DDGS [{backend}]: {query}", flush=True)
        with DDGS(timeout=SEARCH_TIMEOUT) as ddgs:
            search = ddgs.news if kind == "news" else ddgs.text
            rows = search(query, max_results=max_results, backend=backend)
        return _normalize_rows(rows, f"ddgs:{backend}", kind)
    except Exception as error:
        print(f"DDGS [{backend}] failed: {type(error).__name__}", flush=True)
        return []


def _search_api(query, max_results, domains):
    # Search results are discovery only. Never use generated answers as evidence.
    key = os.environ.get("TAVILY_API_KEY", "").strip()
    if not key:
        return []
    try:
        import requests
        response = requests.post(
            "https://api.tavily.com/search",
            headers={"Authorization": f"Bearer {key}"},
            json={"query": query, "search_depth": "basic", "topic": "general",
                  "max_results": min(20, max(1, max_results)),
                  "include_domains": list(domains), "include_answer": False,
                  "include_raw_content": False, "auto_parameters": False},
            timeout=API_TIMEOUT, allow_redirects=False,
        )
        if response.status_code != 200:
            # Do not print the request or API key.
            print(f"Tavily HTTP {response.status_code}", flush=True)
            return []
        results = _normalize_rows(response.json().get("results", []), "tavily")
        print(f"Tavily: {len(results)} trusted results", flush=True)
        return results
    except Exception as error:
        print(f"Tavily failed: {type(error).__name__}", flush=True)
        return []


def _collect(jobs):
    # A shared, bounded pool prevents repeated search calls from creating
    # unlimited threads. The wait budget limits response waiting, not the
    # underlying running network calls, which also have their own timeouts.
    futures = [_SEARCH_POOL.submit(fn, *args) for fn, args in jobs]
    done, pending = wait(futures, timeout=SEARCH_ROUND_LIMIT)
    for future in pending:
        future.cancel()
    if pending:
        print(f"Search round deadline: {len(pending)} unfinished tasks", flush=True)
    results = []
    for future in futures:
        if future in done:
            try:
                results.extend(future.result() or [])
            except Exception as error:
                print(f"Search task failed: {type(error).__name__}", flush=True)
    return results


def _deduplicate(results):
    unique = {}
    for item in results:
        url = item.get("url", "")
        try:
            parsed = urlparse(url)
            if parsed.scheme not in {"http", "https"} or not parsed.hostname:
                continue
            identity = (parsed.hostname.lower().removeprefix("www."),
                        parsed.port, parsed.path.rstrip("/"), parsed.query)
        except (ValueError, TypeError):
            continue
        old = unique.get(identity)
        if old is None or len(item.get("snippet") or "") > len(old.get("snippet") or ""):
            unique[identity] = item
    return list(unique.values())


def search_web(query, max_results=10):
    queries = build_queries(query)
    if not queries:
        return []
    original = queries[0]
    topic = next((q for q in queries[1:] if " site:" not in q), original)
    targeted = next((q for q in queries if " site:" in q), None)
    results = []
    if os.environ.get("TAVILY_API_KEY", "").strip():
        # First search by topic, without assuming the claimed date is true.
        jobs = [(_search_api, (topic, max_results, tuple(TRUST)))]
        if targeted:
            text, domain = targeted.rsplit(" site:", 1)
            jobs.append((_search_api, (text, max_results, (domain,))))
        elif original != topic:
            jobs.append((_search_api, (original, max_results, tuple(TRUST))))
        results = _collect(jobs)
    else:
        print("TAVILY_API_KEY not set; using DDGS fallback only", flush=True)

    # Fall back if the API is unavailable or provides too little diversity.
    if len({item["domain"] for item in results}) < 2:
        # Use two different engines and a topic-focused or official query.
        jobs = [(_search_one, (topic, max_results, "web", "duckduckgo")),
                (_search_one, (targeted or original, max_results, "web", "brave"))]
        results.extend(_collect(jobs))
    results = _deduplicate(results)
    print(f"Search complete: {len(results)} trusted candidates", flush=True)
    return results


# ==========================================
# GOOGLE FACT CHECK API
# ==========================================

def fetch_factchecks(query, max_results=5):

    key = os.environ.get(
        "GOOGLE_FACTCHECK_API_KEY"
    )

    if not key:
        return []

    try:

        import requests

        response = requests.get(
            "https://factchecktools.googleapis.com/v1alpha1/claims:search",
            params={
                "query": query[:200],
                "key": key,
                "pageSize": max_results,
            },
            timeout=5
        )

        response.raise_for_status()

        results = []

        for claim in response.json().get(
            "claims", []
        ):

            for review in claim.get(
                "claimReview", []
            ):

                results.append(
                    _item(
                        review.get("title")
                        or claim.get("text"),
                        review.get("url"),
                        claim.get("text"),
                        "factcheck",
                        classify_rating(
                            review.get(
                                "textualRating"
                            )
                        )
                    )
                )

        return results

    except Exception as error:

        print(
            "Fact Check API warning:",
            type(error).__name__
        )

        return []


# ==========================================
# OPTIONAL RSS RETRIEVAL
# ==========================================

_RSS_CACHE = {
    "time": 0.0,
    "items": [],
}


def fetch_rss(max_age=900):

    now = time.time()

    if (
        now - _RSS_CACHE["time"] < max_age
        and _RSS_CACHE["items"]
    ):
        return _RSS_CACHE["items"]

    try:

        import feedparser

    except ImportError:

        print("feedparser not installed")
        return []

    results = []

    for feed_url in RSS_FEEDS:

        try:

            feed = feedparser.parse(
                feed_url
            )

            for entry in feed.entries[:40]:

                results.append(
                    _item(
                        entry.get("title"),
                        entry.get("link"),
                        entry.get("summary", ""),
                        "rss"
                    )
                )

        except Exception as error:

            print(
                "RSS warning:",
                error
            )

    _RSS_CACHE["time"] = now
    _RSS_CACHE["items"] = results

    return results


# ==========================================
# MAIN EVIDENCE RETRIEVAL FUNCTION
# ==========================================

def gather_evidence(
    claim,
    use_search=True,
    use_factcheck=True,
    use_rss=False
):

    claim = " ".join(
        str(claim).split()
    )

    if not claim:
        return []

    start = time.perf_counter()

    cache_key = (
        claim,
        use_search,
        use_factcheck,
        use_rss,
        bool(os.environ.get("TAVILY_API_KEY", "").strip())
    )

    # --------------------------------------
    # CHECK EXISTING CACHE
    # --------------------------------------

    with _CACHE_LOCK:

        cached = _CACHE.get(
            cache_key
        )

        if (
            cached
            and time.monotonic() - cached[0]
            < CACHE_TTL
        ):

            _CACHE.move_to_end(
                cache_key
            )

            print(
                "Evidence cache hit:",
                claim[:80],
                flush=True
            )

            return deepcopy(
                cached[1]
            )

        _CACHE.pop(
            cache_key,
            None
        )

    # --------------------------------------
    # RETRIEVE EVIDENCE
    # --------------------------------------

    results = []

    if use_search:

        results.extend(
            search_web(claim[:300])
        )

    if use_factcheck:

        results.extend(
            fetch_factchecks(claim)
        )

    # RSS disabled by default for speed.

    if use_rss:

        results.extend(
            fetch_rss()
        )

    # --------------------------------------
    # REMOVE DUPLICATE RESULTS
    # --------------------------------------

    seen = set()
    unique = []

    for item in results:

        url = item.get("url", "")

        if not url or url in seen:
            continue

        seen.add(url)
        unique.append(item)

    # --------------------------------------
    # SAVE TRUSTED RESULTS IN CACHE
    # --------------------------------------

    if len({item["domain"] for item in unique if item.get("trusted")}) >= 2:

        with _CACHE_LOCK:

            _CACHE[cache_key] = (
                time.monotonic(),
                deepcopy(unique)
            )

            _CACHE.move_to_end(
                cache_key
            )

            while len(_CACHE) > CACHE_LIMIT:

                _CACHE.popitem(
                    last=False
                )

    # --------------------------------------
    # DISPLAY PERFORMANCE
    # --------------------------------------

    elapsed = (
        time.perf_counter() - start
    )

    print(
        f"Evidence retrieval: {elapsed:.2f}s; "
        f"{len(unique)} results",
        flush=True
    )

    return unique
