import sys
import time
import hashlib
import tempfile

from pathlib import Path
from threading import Lock
from collections import OrderedDict
from copy import deepcopy

from fastapi import (
    FastAPI,
    HTTPException,
    UploadFile,
    File,
)

from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel


# ==========================================
# PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SRC_DIR = PROJECT_ROOT / "src"
WEBSITE_DIR = PROJECT_ROOT / "website"

sys.path.insert(0, str(SRC_DIR))


# ==========================================
# TRUTHLENS BACKEND IMPORTS
# ==========================================

from models import TruthLensModels
from verify import analyze
from retriever import gather_evidence
from url_extractor import extract_article
from video_processor import transcribe_video


# ==========================================
# PERFORMANCE SETTINGS
# ==========================================

TEXT_CACHE_TTL = 600
URL_CACHE_TTL = 300
VIDEO_CACHE_TTL = 600

MAX_CACHE_ENTRIES = 64
MAX_NLI_SOURCES = 5

MAX_VIDEO_BYTES = 100 * 1024 * 1024

_RESULT_CACHE = OrderedDict()

_CACHE_LOCK = Lock()
_MODEL_LOCK = Lock()


# ==========================================
# CACHE FUNCTIONS
# ==========================================

def make_cache_key(prefix, content):

    digest = hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()

    return f"{prefix}:{digest}"


def get_cached_result(key):

    with _CACHE_LOCK:

        entry = _RESULT_CACHE.get(key)

        if entry is None:
            return None

        expires_at, result = entry

        if time.monotonic() >= expires_at:

            _RESULT_CACHE.pop(key, None)

            return None

        _RESULT_CACHE.move_to_end(key)

        return deepcopy(result)


def save_cached_result(key, result, ttl):

    with _CACHE_LOCK:

        now = time.monotonic()

        # Remove expired entries.

        expired = [
            cache_key
            for cache_key, entry
            in _RESULT_CACHE.items()
            if entry[0] <= now
        ]

        for cache_key in expired:

            _RESULT_CACHE.pop(
                cache_key, None
            )

        # Save new result.

        _RESULT_CACHE[key] = (
            now + ttl,
            deepcopy(result)
        )

        _RESULT_CACHE.move_to_end(key)

        # Prevent unlimited memory usage.

        while len(_RESULT_CACHE) > MAX_CACHE_ENTRIES:

            _RESULT_CACHE.popitem(
                last=False
            )


def cacheable(result):

    # Avoid caching incomplete verification
    # results caused by temporary search failures.

    if (result.get("classification") or {}).get("status") == "error":
        return False

    claims = result.get("claim_results", [])

    if not claims:
        return False

    return all(
        claim.get("verdict") not in {
            "UNVERIFIED",
            "INCONCLUSIVE"
        }
        for claim in claims
    )


# ==========================================
# PERFORMANCE INFORMATION
# ==========================================

def add_performance(
    result,
    start,
    cached=False
):

    elapsed = time.perf_counter() - start

    result["performance"] = {
        "processing_time": round(elapsed, 3),
        "cached": cached
    }

    print(
        f"Total processing time: {elapsed:.3f}s "
        f"| Cache hit: {cached}",
        flush=True
    )

    return result


# ==========================================
# FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="TruthLens API",
    description=(
        "AI-powered fake news detection "
        "and evidence-based claim verification"
    ),
    version="2.2",
)


# ==========================================
# CORS CONFIGURATION
# ==========================================

app.add_middleware(
    CORSMiddleware,

    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",
        "http://localhost:5500",
        "http://127.0.0.1:5500",
        "http://127.0.0.1:5173",
    ],

    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================
# LOAD MACHINE LEARNING MODELS
# ==========================================

print(
    "Loading TruthLens AI models...",
    flush=True
)

model_start = time.perf_counter()

models = TruthLensModels()

print(
    "TruthLens AI models loaded successfully.",
    flush=True
)

print(
    f"Model loading time: "
    f"{time.perf_counter() - model_start:.2f}s",
    flush=True
)


# ==========================================
# THREAD-SAFE MODEL INFERENCE
# ==========================================

def predict_nli(premise, hypothesis):

    with _MODEL_LOCK:

        return models.nli.predict(
            premise,
            hypothesis
        )


def predict_nli_batch(pairs):
    """Use the existing model's batch inference with the same GPU lock."""
    with _MODEL_LOCK:
        nli = models.nli
        batch = getattr(nli, "predict_batch", None)
        if callable(batch):
            return batch(pairs)
        return [nli.predict(premise, hypothesis) for premise, hypothesis in pairs]


predict_nli.batch = predict_nli_batch


def predict_classification(text):
    """Optional article-pattern classifier, not a factual verifier."""
    text = str(text or "").strip()

    # Training data excluded articles shorter than 30 words.
    # Length is only a provisional suitability check, not a guarantee.
    if len(text.split()) < 30:
        return {
            "prediction": "NOT APPLICABLE",
            "scores": {},
            "status": "skipped",
            "reason": "Short factual claims require evidence-based verification.",
            "model_type": "text_classification",
            "factual_verification": False,
        }

    try:
        with _MODEL_LOCK:
            result = dict(models.distilbert.predict(text))
        result["status"] = "completed"
        result["factual_verification"] = False
        return result
    except Exception as error:
        print("Classification error:", type(error).__name__, flush=True)
        return {
            "prediction": "UNAVAILABLE",
            "scores": {},
            "status": "error",
            "reason": "Article classification could not run.",
            "model_type": "text_classification",
            "factual_verification": False,
        }



# ==========================================
# REQUEST MODELS
# ==========================================

class TextRequest(BaseModel):

    text: str


class URLRequest(BaseModel):

    url: str


# ==========================================
# VERDICT DISPLAY INFORMATION
# ==========================================

def get_verdict_display(verdict):

    verdict = str(
        verdict or ""
    ).upper()

    if verdict == "LIKELY TRUE":

        return {
            "label": "Likely True",
            "color": "green",
            "status": "supported",
        }

    if verdict == "LIKELY FALSE OR MISLEADING":

        return {
            "label": "Likely False or Misleading",
            "color": "red",
            "status": "contradicted",
        }

    if verdict == "MIXED EVIDENCE":

        return {
            "label": "Mixed Evidence",
            "color": "amber",
            "status": "mixed",
        }

    if verdict == "INCONCLUSIVE":

        return {
            "label": "Inconclusive",
            "color": "amber",
            "status": "inconclusive",
        }

    if verdict == "MULTIPLE CLAIMS ANALYZED":

        return {
            "label": "Multiple Claims Analyzed",
            "color": "neutral",
            "status": "multiple",
        }

    return {
        "label": "Unverified",
        "color": "grey",
        "status": "unverified",
    }


def attach_display_information(result):

    result["display"] = get_verdict_display(
        result.get("verdict")
    )

    for claim_result in result.get(
        "claim_results", []
    ):

        claim_result["display"] = (
            get_verdict_display(
                claim_result.get("verdict")
            )
        )

    return result


# ==========================================
# MAIN TEXT VERIFICATION
# ==========================================

def verify_text(text):

    start = time.perf_counter()

    if not text or not text.strip():

        raise HTTPException(
            status_code=400,
            detail="Text cannot be empty",
        )

    text = text.strip()

    cache_key = make_cache_key(
        "text",
        text
    )

    # --------------------------------------
    # CHECK RESULT CACHE
    # --------------------------------------

    cached = get_cached_result(cache_key)

    if cached is not None:

        print(
            "Text verification cache hit",
            flush=True
        )

        return add_performance(
            cached,
            start,
            cached=True
        )

    try:

        # ----------------------------------
        # EVIDENCE-BASED VERIFICATION
        # ----------------------------------

        result = analyze(

            text=text,

            nli_fn=predict_nli,

            evidence_fn=gather_evidence,

            max_nli=MAX_NLI_SOURCES,

        )

        # ----------------------------------
        # DISTILBERT CLASSIFICATION
        # ----------------------------------

        classification_start = (
            time.perf_counter()
        )

        result["classification"] = (
            predict_classification(text)
        )

        print(
            f"DistilBERT classification: "
            f"{time.perf_counter() - classification_start:.2f}s",
            flush=True
        )

        # ----------------------------------
        # FRONTEND DISPLAY INFORMATION
        # ----------------------------------

        result["verification_method"] = "live_evidence_based"
        result["classification_note"] = (
            result["classification"].get("reason")
            or "DistilBERT detects learned article patterns, not factual truth."
        )

        result = attach_display_information(
            result
        )

        # ----------------------------------
        # CACHE COMPLETE RESULT
        # ----------------------------------

        if cacheable(result):

            save_cached_result(
                cache_key,
                result,
                TEXT_CACHE_TTL
            )

        return add_performance(
            result,
            start
        )

    except HTTPException:

        raise

    except Exception as error:

        print(
            "Verification error:",
            repr(error),
            flush=True
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "Analysis failed. "
                "Check server logs."
            ),
        ) from error


# ==========================================
# API HOME
# ==========================================

@app.get("/")
def home():

    return {
        "message": "TruthLens API is running",
        "status": "online",
        "website": "/website/",
        "documentation": "/docs",
    }


# ==========================================
# HEALTH CHECK
# ==========================================

@app.get("/health")
def health():

    return {
        "status": "ok",
        "service": "TruthLens",
    }


# ==========================================
# TEXT ANALYSIS
# ==========================================

@app.post("/analyze/text")
def analyze_text(request: TextRequest):

    print(
        "\nStarting text verification...",
        flush=True
    )

    return verify_text(
        request.text
    )


# ==========================================
# URL ANALYSIS
# ==========================================

@app.post("/analyze/url")
def analyze_url(request: URLRequest):

    start = time.perf_counter()

    url = request.url.strip()

    if not url:

        raise HTTPException(
            status_code=400,
            detail="URL cannot be empty",
        )

    print(
        "\nStarting article verification...",
        flush=True
    )

    cache_key = make_cache_key(
        "url",
        url
    )

    # --------------------------------------
    # CHECK ARTICLE CACHE
    # --------------------------------------

    cached = get_cached_result(cache_key)

    if cached is not None:

        print(
            "Article verification cache hit",
            flush=True
        )

        return add_performance(
            cached,
            start,
            cached=True
        )

    # --------------------------------------
    # EXTRACT ARTICLE
    # --------------------------------------

    try:

        extraction_start = time.perf_counter()

        article = extract_article(url)

        if isinstance(article, dict):

            text = (
                article.get("text")
                or article.get("content")
                or ""
            )

        else:

            text = str(article or "")

        if not text.strip():

            raise HTTPException(
                status_code=422,
                detail="Could not extract article text",
            )

        print(
            f"Article extraction: "
            f"{time.perf_counter() - extraction_start:.2f}s",
            flush=True
        )

    except HTTPException:

        raise

    except Exception as error:

        print(
            "URL extraction error:",
            repr(error),
            flush=True
        )

        raise HTTPException(
            status_code=422,
            detail="Could not extract article",
        ) from error

    # --------------------------------------
    # VERIFY ARTICLE
    # --------------------------------------

    result = verify_text(text)

    response = {
        "url": url,
        "analysis": result,
        "metadata": {
            key: article.get(key)
            for key in ("title", "author", "date", "word_count", "final_url", "extraction_method")
        } if isinstance(article, dict) else {},
    }

    if cacheable(result):

        save_cached_result(
            cache_key,
            response,
            URL_CACHE_TTL
        )

    return add_performance(
        response,
        start
    )


# ==========================================
# VIDEO ANALYSIS
# ==========================================

@app.post("/analyze/video")
def analyze_video(
    file: UploadFile = File(...)
):

    start = time.perf_counter()

    print(
        "\nStarting video verification...",
        flush=True
    )

    suffix = Path(
        file.filename or ""
    ).suffix.lower()

    supported_formats = {
        ".mp4",
        ".mov",
        ".mkv",
        ".webm",
    }

    if suffix not in supported_formats:

        raise HTTPException(
            status_code=400,
            detail="Unsupported video format",
        )

    # --------------------------------------
    # SAVE VIDEO AND CALCULATE HASH
    # --------------------------------------

    with tempfile.TemporaryDirectory() as folder:

        path = (
            Path(folder)
            / ("upload" + suffix)
        )

        size = 0

        file_hash = hashlib.sha256()

        with path.open("wb") as output:

            while True:

                chunk = file.file.read(
                    1024 * 1024
                )

                if not chunk:
                    break

                size += len(chunk)

                if size > MAX_VIDEO_BYTES:

                    raise HTTPException(
                        status_code=413,
                        detail="Video exceeds 100 MB",
                    )

                file_hash.update(chunk)

                output.write(chunk)

        if size == 0:

            raise HTTPException(
                status_code=400,
                detail="Video file is empty",
            )

        cache_key = (
            "video:"
            + file_hash.hexdigest()
        )

        # ----------------------------------
        # CHECK VIDEO CACHE
        # ----------------------------------

        cached = get_cached_result(
            cache_key
        )

        if cached is not None:

            print(
                "Video verification cache hit",
                flush=True
            )

            cached["filename"] = file.filename

            return add_performance(
                cached,
                start,
                cached=True
            )

        # ----------------------------------
        # TRANSCRIBE VIDEO
        # ----------------------------------

        try:

            transcription_start = (
                time.perf_counter()
            )

            with _MODEL_LOCK:

                video_result = transcribe_video(
                    str(path)
                )

            transcript = video_result.get(
                "transcript", ""
            )

            if not transcript.strip():

                raise HTTPException(
                    status_code=422,
                    detail="No speech detected",
                )

            print(
                f"Video transcription: "
                f"{time.perf_counter() - transcription_start:.2f}s",
                flush=True
            )

        except HTTPException:

            raise

        except Exception as error:

            print(
                "Video transcription error:",
                repr(error),
                flush=True
            )

            raise HTTPException(
                status_code=500,
                detail="Video transcription failed",
            ) from error

    # --------------------------------------
    # VERIFY TRANSCRIPT
    # --------------------------------------

    result = verify_text(transcript)

    response = {
        "filename": file.filename,
        "transcript": transcript,
        "analysis": result,
    }

    # --------------------------------------
    # CACHE VIDEO RESULT
    # --------------------------------------

    if cacheable(result):

        save_cached_result(
            cache_key,
            response,
            VIDEO_CACHE_TTL
        )

    return add_performance(
        response,
        start
    )


# ==========================================
# FRONTEND WEBSITE HOSTING
# ==========================================

if WEBSITE_DIR.is_dir():

    app.mount(
        "/website",

        StaticFiles(
            directory=str(WEBSITE_DIR),
            html=True,
        ),

        name="website",
    )

    print(
        "TruthLens website available at "
        "http://127.0.0.1:8000/website/",
        flush=True
    )

else:

    print(
        "WARNING: Website folder not found:",
        WEBSITE_DIR,
        flush=True
    )
