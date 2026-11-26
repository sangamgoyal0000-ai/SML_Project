
"""
TruthLens - Enhanced AI Model Integration

Features:
- GPU accelerated inference
- Batch NLI predictions
- Dynamic batch size reduction
- Automatic CPU fallback
- Model label validation
- Thread-safe lazy loading
- Existing API compatibility
"""

import re
import time
import math

from pathlib import Path
from threading import RLock


# ==========================================
# MODEL PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DISTILBERT_PATH = (
    BASE_DIR / "models" / "distilbert_fake_news_v2"
)

FAKE_MODEL = (
    "hamzab/roberta-fake-news-classification"
)

AI_MODEL = (
    "Hello-SimpleAI/chatgpt-detector-roberta"
)

NLI_MODEL = (
    "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
)


# ==========================================
# CONFIGURATION
# ==========================================

DISTILBERT_MAX_LENGTH = 256

NLI_MAX_LENGTH = 512

NLI_BATCH_SIZE = 4

USE_GPU_FOR_NLI = True


# ==========================================
# DEVICE SELECTION
# ==========================================

def get_device():

    import torch

    return (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def split_title(text):

    text = " ".join(
        str(text).split()
    )

    parts = re.split(
        r"(?<=[.!?])\s+",
        text,
        maxsplit=1
    )

    title = parts[0][:200]

    body = (
        parts[1]
        if len(parts) > 1
        else ""
    )

    return title, body


def validate_probabilities(probabilities):

    if not probabilities:

        raise ValueError(
            "Model returned empty probabilities."
        )

    if not all(

        math.isfinite(value)
        and 0 <= value <= 1

        for value in probabilities

    ):

        raise ValueError(
            "Model returned invalid probabilities."
        )


# ==========================================
# TRAINED DISTILBERT MODEL
# ==========================================

class TrainedDistilBERT:

    """
    Classifies text based on patterns learned
    from the training dataset.

    This classification does not independently
    establish whether a news claim is true.
    """

    def __init__(self, model_path=None):

        import torch

        from transformers import (
            AutoTokenizer,
            AutoModelForSequenceClassification
        )

        self.torch = torch

        self.lock = RLock()

        self.model_path = Path(
            model_path or DISTILBERT_PATH
        )

        if not self.model_path.is_dir():

            raise FileNotFoundError(
                f"DistilBERT model not found: "
                f"{self.model_path}"
            )

        self.device = get_device()

        start = time.perf_counter()

        print(
            "Loading trained TruthLens DistilBERT...",
            flush=True
        )

        self.tokenizer = (
            AutoTokenizer.from_pretrained(
                str(self.model_path)
            )
        )

        self.model = (
            AutoModelForSequenceClassification
            .from_pretrained(
                str(self.model_path)
            )
        )

        try:

            self.model.to(self.device)

        except torch.cuda.OutOfMemoryError:

            self.device = "cpu"

            self.model.to("cpu")

            torch.cuda.empty_cache()

        self.model.eval()

        self.id2label = {

            int(key): str(value).upper()

            for key, value
            in self.model.config.id2label.items()

        }

        if set(self.id2label.values()) != {
            "REAL", "FAKE"
        }:

            raise ValueError(

                "Unexpected DistilBERT labels: "
                f"{self.id2label}. "
                "Check the saved training configuration."

            )

        print(
            f"DistilBERT labels: {self.id2label}",
            flush=True
        )

        print(
            f"DistilBERT device: {self.device}",
            flush=True
        )

        print(

            f"DistilBERT loaded in "
            f"{time.perf_counter() - start:.2f}s",

            flush=True

        )

    # --------------------------------------
    # MODEL INFERENCE
    # --------------------------------------

    def _forward(self, inputs):

        inputs = {

            key: value.to(self.device)

            for key, value in inputs.items()

        }

        with self.torch.inference_mode():

            logits = self.model(
                **inputs
            ).logits

            probabilities = self.torch.softmax(

                logits.float(),

                dim=-1

            )[0]

        return probabilities.cpu().tolist()

    # --------------------------------------
    # PREDICTION
    # --------------------------------------

    def predict(self, text):

        text = str(text or "").strip()

        if not text:

            raise ValueError(
                "Text cannot be empty."
            )

        with self.lock:

            inputs = self.tokenizer(

                text,

                return_tensors="pt",

                truncation=True,

                max_length=DISTILBERT_MAX_LENGTH

            )

            try:

                probabilities = self._forward(
                    inputs
                )

            except self.torch.cuda.OutOfMemoryError:

                if self.device != "cuda":

                    raise

                probabilities = None

            if probabilities is None:

                print(

                    "DistilBERT GPU memory insufficient. "
                    "Switching to CPU.",

                    flush=True

                )

                self.device = "cpu"

                self.model.to("cpu")

                self.torch.cuda.empty_cache()

                probabilities = self._forward(
                    inputs
                )

            validate_probabilities(
                probabilities
            )

            scores = {

                self.id2label[index]: float(value)

                for index, value
                in enumerate(probabilities)

            }

            prediction = max(
                scores,
                key=scores.get
            )

            return {

                "prediction": prediction,

                "scores": scores,

                "device": self.device,

                "model_type": "text_classification",

                "factual_verification": False

            }

    def p_fake(self, text):

        result = self.predict(text)

        return result["scores"].get("FAKE")


# ==========================================
# PRETRAINED STYLE CLASSIFIER
# ==========================================

class StyleModel:

    """
    Detects writing patterns associated
    with misinformation.
    """

    def __init__(self, name=FAKE_MODEL):

        from transformers import pipeline

        self.lock = RLock()

        self.pipe = pipeline(

            "text-classification",

            model=name,

            device=-1,

            truncation=True,

            max_length=512

        )

    def p_fake(self, text):

        title, body = split_title(text)

        formatted_text = (

            f"<title>{title}"
            f"<content>{body}<end>"

        )

        with self.lock:

            result = self.pipe(
                formatted_text
            )[0]

        label = result["label"].upper()

        score = float(result["score"])

        if "FAKE" in label:

            return score

        if "REAL" in label or "TRUE" in label:

            return 1.0 - score

        print(
            "Unknown style label:",
            label,
            flush=True
        )

        return None


# ==========================================
# AI TEXT DETECTOR
# ==========================================

class AIDetector:

    """
    Estimates whether text resembles
    AI-generated writing.
    """

    def __init__(self, name=AI_MODEL):

        from transformers import pipeline

        self.lock = RLock()

        self.pipe = pipeline(

            "text-classification",

            model=name,

            device=-1,

            truncation=True,

            max_length=512

        )

    def p_ai(self, text):

        with self.lock:

            result = self.pipe(
                str(text)
            )[0]

        label = result["label"].upper()

        score = float(result["score"])

        if "CHATGPT" in label or label == "AI":

            return score

        if "HUMAN" in label:

            return 1.0 - score

        print(

            "Unrecognized AI detector label:",

            label,

            flush=True

        )

        return None


# ==========================================
# ENHANCED DEBERTA NLI MODEL
# ==========================================

class NLIModel:

    """
    Natural Language Inference model.

    Premise:
        Evidence retrieved from news articles.

    Hypothesis:
        Claim submitted by the user.

    Outputs:
        Entailment
        Neutral
        Contradiction
    """

    def __init__(self, name=NLI_MODEL):

        import torch

        from transformers import (
            AutoTokenizer,
            AutoModelForSequenceClassification
        )

        self.torch = torch

        self.lock = RLock()

        self.device = (

            get_device()

            if USE_GPU_FOR_NLI

            else "cpu"

        )

        self.batch_size = NLI_BATCH_SIZE

        start = time.perf_counter()

        print(
            "Loading DeBERTa NLI model...",
            flush=True
        )

        self.tokenizer = (
            AutoTokenizer.from_pretrained(
                name
            )
        )

        self.model = (
            AutoModelForSequenceClassification
            .from_pretrained(name)
        )

        try:

            self.model.to(self.device)

        except torch.cuda.OutOfMemoryError:

            self.device = "cpu"

            self.model.to("cpu")

            torch.cuda.empty_cache()

        self.model.eval()

        self.id2label = {

            int(key): str(value).lower()

            for key, value
            in self.model.config.id2label.items()

        }

        expected_labels = {

            "entailment",

            "neutral",

            "contradiction"

        }

        if set(self.id2label.values()) != expected_labels:

            raise ValueError(

                f"Unexpected NLI model labels: "
                f"{self.id2label}"

            )

        print(

            f"NLI labels: {self.id2label}",

            flush=True

        )

        print(

            f"NLI device: {self.device}",

            flush=True

        )

        print(

            f"NLI batch size: {self.batch_size}",

            flush=True

        )

        print(

            f"NLI loaded in "
            f"{time.perf_counter() - start:.2f}s",

            flush=True

        )

    # ======================================
    # TOKENIZE MULTIPLE EVIDENCE PAIRS
    # ======================================

    def _prepare_batch(self, pairs):

        premises = [

            str(premise)

            for premise, _ in pairs

        ]

        hypotheses = [

            str(hypothesis)

            for _, hypothesis in pairs

        ]

        inputs = self.tokenizer(

            premises,

            hypotheses,

            padding=True,

            truncation="longest_first",

            max_length=NLI_MAX_LENGTH,

            return_tensors="pt"

        )

        return inputs

    # ======================================
    # BATCH FORWARD PASS
    # ======================================

    def _forward_batch(self, inputs):

        inputs = {

            key: value.to(self.device)

            for key, value in inputs.items()

        }

        with self.torch.inference_mode():

            logits = self.model(
                **inputs
            ).logits

            probabilities = self.torch.softmax(

                logits.float(),

                dim=-1

            )

        return probabilities.cpu().tolist()

    # ======================================
    # FORMAT MODEL OUTPUT
    # ======================================

    def _format_result(self, probabilities):

        validate_probabilities(
            probabilities
        )

        result = {

            self.id2label[index]: float(value)

            for index, value
            in enumerate(probabilities)

        }

        return {

            "entailment": result["entailment"],

            "neutral": result["neutral"],

            "contradiction": result["contradiction"]

        }

    # ======================================
    # CPU FALLBACK
    # ======================================

    def _switch_to_cpu(self):

        print(

            "NLI GPU memory insufficient. "
            "Switching to CPU.",

            flush=True

        )

        self.device = "cpu"

        self.model.to("cpu")

        self.torch.cuda.empty_cache()

    # ======================================
    # BATCH NLI PREDICTION
    # ======================================

    def predict_batch(
        self,
        pairs,
        batch_size=None
    ):

        """
        Input:
            [
                (evidence_1, claim_1),
                (evidence_2, claim_2)
            ]

        Output:
            [
                {
                    "entailment": ...,
                    "neutral": ...,
                    "contradiction": ...
                },
                ...
            ]
        """

        pairs = list(pairs)

        if not pairs:

            return []

        for premise, hypothesis in pairs:

            if not str(premise).strip():

                raise ValueError(
                    "Evidence cannot be empty."
                )

            if not str(hypothesis).strip():

                raise ValueError(
                    "Claim cannot be empty."
                )

        requested_size = (

            self.batch_size

            if batch_size is None

            else int(batch_size)

        )

        current_batch_size = max(

            1,

            min(
                requested_size,
                NLI_BATCH_SIZE
            )

        )

        results = []

        start = time.perf_counter()

        with self.lock:

            position = 0

            while position < len(pairs):

                batch = pairs[

                    position:

                    position + current_batch_size

                ]

                inputs = self._prepare_batch(
                    batch
                )

                try:

                    probabilities = (
                        self._forward_batch(inputs)
                    )

                except self.torch.cuda.OutOfMemoryError:

                    if self.device != "cuda":

                        raise

                    probabilities = None

                # --------------------------
                # GPU MEMORY RECOVERY
                # --------------------------

                if probabilities is None:

                    self.torch.cuda.empty_cache()

                    if current_batch_size > 1:

                        current_batch_size = max(

                            1,

                            current_batch_size // 2

                        )

                        self.batch_size = (
                            current_batch_size
                        )

                        print(

                            "Reducing NLI batch size to "
                            f"{current_batch_size}",

                            flush=True

                        )

                        continue

                    self._switch_to_cpu()

                    continue

                # --------------------------
                # SAVE PREDICTIONS
                # --------------------------

                for row in probabilities:

                    results.append(

                        self._format_result(row)

                    )

                position += len(batch)

        elapsed = time.perf_counter() - start

        print(

            f"NLI evaluated {len(pairs)} pair(s) "
            f"in {elapsed:.3f}s "
            f"on {self.device}",

            flush=True

        )

        return results

    # ======================================
    # SINGLE PREDICTION
    # ======================================

    def predict(self, premise, hypothesis):

        results = self.predict_batch(

            [

                (premise, hypothesis)

            ],

            batch_size=1

        )

        return results[0]


# ==========================================
# MAIN MODEL MANAGER
# ==========================================

class TruthLensModels:

    """
    Thread-safe lazy loading of AI models.
    """

    def __init__(self):

        self._distilbert = None

        self._style = None

        self._ai = None

        self._nli = None

        self._load_lock = RLock()

    # --------------------------------------
    # DISTILBERT
    # --------------------------------------

    @property
    def distilbert(self):

        with self._load_lock:

            if self._distilbert is None:

                self._distilbert = (
                    TrainedDistilBERT()
                )

            return self._distilbert

    # --------------------------------------
    # STYLE CLASSIFIER
    # --------------------------------------

    @property
    def style(self):

        with self._load_lock:

            if self._style is None:

                self._style = StyleModel()

            return self._style

    # --------------------------------------
    # AI DETECTOR
    # --------------------------------------

    @property
    def ai(self):

        with self._load_lock:

            if self._ai is None:

                self._ai = AIDetector()

            return self._ai

    # --------------------------------------
    # DEBERTA NLI
    # --------------------------------------

    @property
    def nli(self):

        with self._load_lock:

            if self._nli is None:

                self._nli = NLIModel()

            return self._nli

    # --------------------------------------
    # OPTIONAL MODEL PRELOADING
    # --------------------------------------

    def preload(
        self,
        load_distilbert=True,
        load_nli=True
    ):

        start = time.perf_counter()

        if load_nli:

            _ = self.nli

        if load_distilbert:

            _ = self.distilbert

        print(

            f"Model preloading completed in "
            f"{time.perf_counter() - start:.2f}s",

            flush=True

        )
