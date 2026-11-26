
"""
TruthLens - Optimized Video Transcription

Features:
- Lightweight Whisper model
- GPU acceleration
- Cached model loading
- Faster decoding
- CPU fallback
- Performance monitoring
"""

import time
import torch
import whisper

from pathlib import Path
from threading import Lock


# ==========================================
# PERFORMANCE SETTINGS
# ==========================================

WHISPER_MODEL = "tiny.en"

LANGUAGE = "en"

USE_GPU = True


# ==========================================
# MODEL CACHE
# ==========================================

_model = None

_device = None

_MODEL_LOCK = Lock()


# ==========================================
# LOAD WHISPER MODEL
# ==========================================

def load_whisper_model():

    global _model
    global _device

    if _model is not None:
        return _model

    start = time.perf_counter()

    _device = (
        "cuda"
        if USE_GPU and torch.cuda.is_available()
        else "cpu"
    )

    print(
        f"Loading Whisper {WHISPER_MODEL}...",
        flush=True
    )

    print(
        f"Whisper device: {_device}",
        flush=True
    )

    try:

        _model = whisper.load_model(
            WHISPER_MODEL,
            device=_device
        )

    except torch.cuda.OutOfMemoryError:

        print(
            "Whisper GPU memory insufficient. "
            "Switching to CPU.",
            flush=True
        )

        _device = "cpu"

        torch.cuda.empty_cache()

        _model = whisper.load_model(
            WHISPER_MODEL,
            device="cpu"
        )

    _model.eval()

    print(
        f"Whisper loaded in "
        f"{time.perf_counter() - start:.2f}s",
        flush=True
    )

    return _model


# ==========================================
# FAST TRANSCRIPTION
# ==========================================

def _run_transcription(model, video_path):

    with torch.inference_mode():

        return model.transcribe(

            str(video_path),

            language=LANGUAGE,

            task="transcribe",

            # Keep full precision to prevent
            # previous CUDA NaN issues.
            fp16=False,

            # Use fast greedy decoding.
            temperature=0.0,

            beam_size=None,

            best_of=None,

            # Avoid repeating previous text.
            condition_on_previous_text=False,

            # Word timestamps are not needed.
            word_timestamps=False,

            verbose=None

        )


# ==========================================
# MAIN VIDEO TRANSCRIPTION FUNCTION
# ==========================================

def transcribe_video(video_path):

    global _model
    global _device

    total_start = time.perf_counter()

    video_path = Path(video_path)

    # --------------------------------------
    # VALIDATE VIDEO
    # --------------------------------------

    if not video_path.is_file():

        raise FileNotFoundError(
            f"Video not found: {video_path}"
        )

    if video_path.stat().st_size == 0:

        raise ValueError(
            "Video file is empty."
        )

    # --------------------------------------
    # LOAD MODEL AND TRANSCRIBE
    # --------------------------------------

    with _MODEL_LOCK:

        model = load_whisper_model()

        print(
            f"Transcribing video using {_device}...",
            flush=True
        )

        transcription_start = (
            time.perf_counter()
        )

        retry_on_cpu = False

        try:

            result = _run_transcription(
                model,
                video_path
            )

        except torch.cuda.OutOfMemoryError:

            if _device != "cuda":
                raise

            retry_on_cpu = True

        except ValueError as error:

            message = str(error).lower()

            if (
                _device == "cuda"
                and (
                    "nan" in message
                    or "invalid values" in message
                )
            ):

                retry_on_cpu = True

            else:

                raise

        # ----------------------------------
        # CPU FALLBACK
        # ----------------------------------

        if retry_on_cpu:

            print(
                "GPU transcription failed. "
                "Retrying on CPU...",
                flush=True
            )

            model.to("cpu")

            _model = model

            _device = "cpu"

            torch.cuda.empty_cache()

            result = _run_transcription(
                _model,
                video_path
            )

    # --------------------------------------
    # PROCESS TRANSCRIPT
    # --------------------------------------

    transcript = str(
        result.get("text", "")
    ).strip()

    word_count = len(
        transcript.split()
    )

    transcription_time = (
        time.perf_counter()
        - transcription_start
    )

    total_time = (
        time.perf_counter()
        - total_start
    )

    # --------------------------------------
    # PERFORMANCE LOGGING
    # --------------------------------------

    print(
        "Transcription completed!",
        flush=True
    )

    print(
        f"Words extracted: {word_count}",
        flush=True
    )

    print(
        f"Transcription time: "
        f"{transcription_time:.2f}s",
        flush=True
    )

    print(
        f"Total video processing time: "
        f"{total_time:.2f}s",
        flush=True
    )

    # --------------------------------------
    # RETURN RESULT
    # --------------------------------------

    return {

        "transcript": transcript,

        "language": result.get(
            "language",
            LANGUAGE
        ),

        "word_count": word_count,

        "processing_time": round(
            total_time,
            3
        ),

        "device": _device,

        "model": WHISPER_MODEL

    }
