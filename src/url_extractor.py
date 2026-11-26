
"""
TruthLens - Enhanced Article Extraction

Features:
- HTTP request timeouts
- Trafilatura extraction
- BeautifulSoup fallback
- Article metadata extraction
- Publication date extraction
- Article caching
- URL security validation
- Redirect validation
- Performance monitoring
"""

import ipaddress
import socket
import time
import re

from urllib.parse import urlparse, urljoin
from collections import OrderedDict
from threading import Lock
from copy import deepcopy

import requests
import trafilatura

from bs4 import BeautifulSoup


# ==========================================
# CONFIGURATION
# ==========================================

REQUEST_TIMEOUT = (5, 10)

CACHE_TTL = 300

CACHE_LIMIT = 128

MIN_WORDS = 30

MAX_REDIRECTS = 5

MAX_DOWNLOAD_BYTES = 5 * 1024 * 1024

MAX_ARTICLE_CHARS = 50000


HEADERS = {

    "User-Agent": "TruthLens/2.2 (Educational article verification)",

    "Accept": (
        "text/html,application/xhtml+xml,"
        "application/xml;q=0.9,*/*;q=0.8"
    ),

    "Accept-Language": "en-IN,en;q=0.9"

}


# ==========================================
# ARTICLE CACHE
# ==========================================

_CACHE = OrderedDict()

_CACHE_LOCK = Lock()


def get_cached_article(url):

    with _CACHE_LOCK:

        cached = _CACHE.get(url)

        if cached is None:
            return None

        timestamp, article = cached

        if time.monotonic() - timestamp > CACHE_TTL:

            _CACHE.pop(url, None)

            return None

        _CACHE.move_to_end(url)

        print(
            "Article cache hit:",
            url,
            flush=True
        )

        return deepcopy(article)


def save_cached_article(url, article):

    with _CACHE_LOCK:

        _CACHE[url] = (

            time.monotonic(),

            deepcopy(article)

        )

        _CACHE.move_to_end(url)

        while len(_CACHE) > CACHE_LIMIT:

            _CACHE.popitem(last=False)


# ==========================================
# URL SECURITY VALIDATION
# ==========================================

def validate_url(url):

    url = str(url or "").strip()

    parsed = urlparse(url)

    if (

        parsed.scheme not in ("http", "https")

        or not parsed.hostname

    ):

        raise ValueError(
            "Enter a valid HTTP or HTTPS URL."
        )

    if parsed.username or parsed.password:

        raise ValueError(
            "URLs containing credentials are not allowed."
        )

    hostname = parsed.hostname.lower()

    if (

        hostname == "localhost"

        or hostname.endswith(".localhost")

        or hostname.endswith(".local")

    ):

        raise ValueError(
            "Local URLs are not allowed."
        )

    try:

        port = parsed.port

        if port not in (None, 80, 443):

            raise ValueError(
                "Unsupported URL port."
            )

        addresses = socket.getaddrinfo(
            hostname,
            port or (
                443 if parsed.scheme == "https"
                else 80
            )
        )

    except socket.gaierror as error:

        raise ValueError(
            "Unable to resolve the website address."
        ) from error

    for address in addresses:

        ip = ipaddress.ip_address(
            address[4][0]
        )

        if not ip.is_global:

            raise ValueError(
                "Private or local network URLs "
                "are not allowed."
            )

    return url


# ==========================================
# DOWNLOAD ARTICLE
# ==========================================

def download_article(url):

    current_url = validate_url(url)

    with requests.Session() as session:

        session.trust_env = False

        for _ in range(MAX_REDIRECTS + 1):

            validate_url(current_url)

            with session.get(

                current_url,

                headers=HEADERS,

                timeout=REQUEST_TIMEOUT,

                allow_redirects=False,

                stream=True

            ) as response:

                # Validate every redirect destination.

                if response.is_redirect:

                    location = response.headers.get(
                        "Location"
                    )

                    if not location:

                        raise ValueError(
                            "Invalid website redirect."
                        )

                    current_url = urljoin(
                        current_url,
                        location
                    )

                    continue

                if response.status_code in (401, 403):

                    raise ValueError(
                        "The website restricts article access. "
                        "Try another source or paste the article text."
                    )

                if response.status_code == 429:

                    raise ValueError(
                        "The website is rate limiting requests. "
                        "Try again later."
                    )

                response.raise_for_status()

                content_type = response.headers.get(
                    "Content-Type", ""
                ).lower()

                if content_type and not any(

                    value in content_type

                    for value in (
                        "text/html",
                        "application/xhtml+xml"
                    )

                ):

                    raise ValueError(
                        "The URL does not contain an HTML article."
                    )

                chunks = []

                total_size = 0

                for chunk in response.iter_content(
                    chunk_size=65536
                ):

                    if not chunk:
                        continue

                    total_size += len(chunk)

                    if total_size > MAX_DOWNLOAD_BYTES:

                        raise ValueError(
                            "The webpage is too large."
                        )

                    chunks.append(chunk)

                content = b"".join(chunks)

                if not content:

                    raise ValueError(
                        "The website returned an empty page."
                    )

                return content, current_url

    raise ValueError(
        "Too many website redirects."
    )


# ==========================================
# CLEAN EXTRACTED TEXT
# ==========================================

def clean_article_text(text):

    if not text:

        return ""

    lines = str(text).splitlines()

    cleaned = []

    seen = set()

    for line in lines:

        line = " ".join(line.split())

        if not line:

            continue

        if line in seen:

            continue

        seen.add(line)

        cleaned.append(line)

    return "\n".join(cleaned)[
        :MAX_ARTICLE_CHARS
    ].strip()


# ==========================================
# PRIMARY EXTRACTION - TRAFILATURA
# ==========================================

def extract_with_trafilatura(html, url):

    try:

        text = trafilatura.extract(

            html,

            url=url,

            include_comments=False,

            include_tables=False,

            include_links=False,

            favor_precision=True

        )

        text = clean_article_text(text)

        if len(text.split()) >= MIN_WORDS:

            return text

        # Retry with higher recall.

        text = trafilatura.extract(

            html,

            url=url,

            include_comments=False,

            include_tables=False,

            favor_recall=True

        )

        return clean_article_text(text)

    except Exception as error:

        print(
            "Trafilatura warning:",
            error,
            flush=True
        )

        return ""


# ==========================================
# FALLBACK EXTRACTION - BEAUTIFULSOUP
# ==========================================

def extract_with_beautifulsoup(html):

    try:

        soup = BeautifulSoup(
            html,
            "html.parser"
        )

        # Remove common non-article elements.

        for tag in soup.select(

            "script, style, nav, footer, "
            "header, aside, iframe, form, "
            "noscript, button, svg"

        ):

            tag.decompose()

        selectors = [

            "article",

            "[itemprop='articleBody']",

            ".article-body",

            ".article-content",

            ".story-content",

            ".story-body",

            ".story-details",

            ".article__body",

            ".article-text",

            "main"

        ]

        candidates = []

        for selector in selectors:

            for container in soup.select(selector):

                paragraphs = container.find_all("p")

                text = "\n".join(

                    p.get_text(" ", strip=True)

                    for p in paragraphs

                    if len(
                        p.get_text(" ", strip=True).split()
                    ) >= 8

                )

                text = clean_article_text(text)

                if len(text.split()) >= MIN_WORDS:

                    candidates.append(text)

        if candidates:

            return max(
                candidates,
                key=lambda text: len(text.split())
            )

        return ""

    except Exception as error:

        print(
            "BeautifulSoup warning:",
            error,
            flush=True
        )

        return ""


# ==========================================
# METADATA EXTRACTION
# ==========================================

def extract_article_metadata(html):

    title = ""

    date = ""

    description = ""

    author = ""

    # Primary metadata extraction.

    try:

        metadata = trafilatura.extract_metadata(
            html
        )

        if metadata:

            title = metadata.title or ""

            date = metadata.date or ""

            description = (
                metadata.description or ""
            )

            author = metadata.author or ""

    except Exception:

        pass

    # HTML metadata fallback.

    soup = BeautifulSoup(
        html,
        "html.parser"
    )

    def get_meta(name):

        tag = (

            soup.find(
                "meta",
                attrs={"property": name}
            )

            or soup.find(
                "meta",
                attrs={"name": name}
            )

        )

        if tag:

            return str(
                tag.get("content", "")
            ).strip()

        return ""

    if not title:

        title = get_meta("og:title")

    if not title and soup.title:

        title = soup.title.get_text(
            " ",
            strip=True
        )

    if not date:

        date = (

            get_meta("article:published_time")

            or get_meta("datePublished")

            or get_meta("pubdate")

        )

    if not description:

        description = (

            get_meta("og:description")

            or get_meta("description")

        )

    if not author:

        author = get_meta("author")

    return {

        "title": title,

        "date": date,

        "description": description,

        "author": author

    }


# ==========================================
# SELECT RELEVANT ARTICLE PARAGRAPHS
# ==========================================

def extract_relevant_passages(
    text,
    claim,
    max_passages=3
):

    stop_words = {

        "the", "a", "an", "is", "was",
        "were", "are", "in", "on", "of",
        "to", "for", "and", "by", "with",
        "at", "it", "has", "have", "had",
        "also", "that", "this", "from"

    }

    def tokenize(value):

        return {

            word

            for word in re.findall(
                r"\b[\w-]+\b",
                str(value).lower()
            )

            if word not in stop_words

        }

    claim_words = tokenize(claim)

    if not claim_words:

        return []

    paragraphs = re.split(
        r"\n+",
        str(text)
    )

    candidates = []

    for paragraph in paragraphs:

        paragraph = paragraph.strip()

        if len(paragraph.split()) < 8:

            continue

        # Split very long paragraphs into
        # smaller overlapping word windows.

        words = paragraph.split()

        if len(words) > 120:

            chunks = [

                " ".join(words[i:i + 120])

                for i in range(
                    0,
                    len(words),
                    90
                )

            ]

        else:

            chunks = [paragraph]

        for chunk in chunks:

            passage_words = tokenize(chunk)

            overlap = (
                claim_words & passage_words
            )

            relevance = (

                len(overlap)
                / len(claim_words)

            )

            if relevance > 0:

                candidates.append({

                    "text": chunk,

                    "relevance": round(
                        relevance,
                        4
                    )

                })

    candidates.sort(

        key=lambda item: item["relevance"],

        reverse=True

    )

    return candidates[:max_passages]


# ==========================================
# MAIN ARTICLE EXTRACTION
# ==========================================

def extract_article(url):

    start = time.perf_counter()

    url = validate_url(url)

    cached = get_cached_article(url)

    if cached is not None:

        return cached

    print(

        "Downloading article:",

        url,

        flush=True

    )

    try:

        html, final_url = download_article(
            url
        )

    except requests.Timeout as error:

        raise ValueError(
            "The news website took too long to respond."
        ) from error

    except requests.RequestException as error:

        raise ValueError(
            "Unable to download the article. "
            "Try another URL or paste the article text."
        ) from error

    # --------------------------------------
    # PRIMARY EXTRACTION
    # --------------------------------------

    text = extract_with_trafilatura(
        html,
        final_url
    )

    method = "trafilatura"

    # --------------------------------------
    # FALLBACK EXTRACTION
    # --------------------------------------

    if len(text.split()) < MIN_WORDS:

        print(

            "Trying BeautifulSoup fallback...",

            flush=True

        )

        fallback_text = (
            extract_with_beautifulsoup(html)
        )

        if len(fallback_text.split()) > len(
            text.split()
        ):

            text = fallback_text

            method = "beautifulsoup"

    if len(text.split()) < MIN_WORDS:

        raise ValueError(

            "Unable to extract enough article text. "
            "The page may require JavaScript, "
            "a subscription or restricted access."

        )

    # --------------------------------------
    # EXTRACT METADATA
    # --------------------------------------

    metadata = extract_article_metadata(
        html
    )

    elapsed = (
        time.perf_counter() - start
    )

    result = {

        "url": url,

        "final_url": final_url,

        "title": metadata["title"],

        "text": text,

        "word_count": len(text.split()),

        "date": metadata["date"],

        "description": metadata["description"],

        "author": metadata["author"],

        "extraction_method": method,

        "processing_time": round(
            elapsed,
            3
        )

    }

    save_cached_article(
        url,
        result
    )

    # --------------------------------------
    # PERFORMANCE LOGGING
    # --------------------------------------

    print(

        f"Article extracted in {elapsed:.2f}s",

        flush=True

    )

    print(

        f"Extraction method: {method}",

        flush=True

    )

    print(

        f"Article title: {result['title']}",

        flush=True

    )

    print(

        f"Publication date: {result['date']}",

        flush=True

    )

    print(

        f"Words extracted: {result['word_count']}",

        flush=True

    )

    return result
