
import time
import fact_guard

from models import TruthLensModels


# ==========================================
# MODEL INITIALIZATION
# ==========================================

models = TruthLensModels()


# ==========================================
# FACT GUARD COMPATIBILITY
# ==========================================

compare_dated_event = getattr(
    fact_guard,
    "compare_dated_event",
    None
)

build_contextual_premise = getattr(
    fact_guard,
    "build_contextual_premise",
    None
)

HAS_DATE_RULE = callable(compare_dated_event)
HAS_CONTEXT_RULE = callable(build_contextual_premise)

if not HAS_DATE_RULE:
    print("WARNING: Structured date comparison unavailable")

    def compare_dated_event(claim, passage):
        return None


if not HAS_CONTEXT_RULE:
    print("WARNING: Context restoration unavailable")

    def build_contextual_premise(claim, sentence, title=""):
        return sentence


# ==========================================
# VERIFICATION TEST CASES
# ==========================================

cases = [
    {
        "name": "Correct launch date",
        "claim": "Chandrayaan-3 was launched on July 14, 2023.",
        "evidence": "Chandrayaan-3 was launched on July 14, 2023.",
        "title": "Chandrayaan-3 mission",
        "expected": "entailment"
    },
    {
        "name": "Incorrect launch date",
        "claim": "Chandrayaan-3 was launched on July 14, 2020.",
        "evidence": "Chandrayaan-3 was launched on July 14, 2023.",
        "title": "Chandrayaan-3 mission",
        "expected": "contradiction"
    },
    {
        "name": "Active voice",
        "claim": "ISRO launched Chandrayaan-3 on July 14, 2023.",
        "evidence": "Chandrayaan-3 was launched by ISRO on July 14, 2023.",
        "title": "Chandrayaan-3 mission",
        "expected": "entailment"
    },
    {
        "name": "Indirect entity reference",
        "claim": "Chandrayaan-3 was launched on July 14, 2023.",
        "evidence": "The satellite was successfully launched on-board LVM3 from SDSC SHAR, Sriharikota on July 14, 2023, at 14:35 Hrs.",
        "title": "Chandrayaan-3 Fly-by",
        "expected": "entailment"
    },
    {
        "name": "Abbreviated entity",
        "claim": "Chandrayaan-3 was launched on July 14, 2023.",
        "evidence": "CH-3 was launched on July 14, 2023, from Sriharikota on an LVM3 rocket.",
        "title": "ISRO Tracks Chandrayaan-3 Module",
        "expected": "entailment"
    },
    {
        "name": "Different entity",
        "claim": "Chandrayaan-3 was launched on July 14, 2023.",
        "evidence": "Chandrayaan-1 was launched on October 22, 2008.",
        "title": "Chandrayaan-1 mission",
        "expected": "neutral"
    },
    {
        "name": "Different event",
        "claim": "Chandrayaan-3 was launched on July 14, 2023.",
        "evidence": "Chandrayaan-3 landed on August 23, 2023.",
        "title": "Chandrayaan-3 mission",
        "expected": "neutral"
    },
    {
        "name": "Missing year",
        "claim": "Chandrayaan-3 was launched on July 14, 2023.",
        "evidence": "Chandrayaan-3 was launched on July 14.",
        "title": "Chandrayaan-3 mission",
        "expected": "neutral"
    },
    {
        "name": "Correct independence date",
        "claim": "India gained independence on August 15, 1947.",
        "evidence": "India became independent on August 15, 1947.",
        "title": "Indian independence",
        "expected": "entailment"
    },
    {
        "name": "Incorrect independence date",
        "claim": "India gained independence on August 15, 1950.",
        "evidence": "India became independent on August 15, 1947.",
        "title": "Indian independence",
        "expected": "contradiction"
    },
    {
        "name": "Correct numerical claim",
        "claim": "The Earth has one natural satellite.",
        "evidence": "Earth has one natural satellite, the Moon.",
        "title": "Earth and Moon",
        "expected": "entailment"
    },
    {
        "name": "Incorrect numerical claim",
        "claim": "The Earth has five natural satellites.",
        "evidence": "Earth has only one natural satellite.",
        "title": "Earth and Moon",
        "expected": "contradiction"
    }
]


# ==========================================
# NLI PREDICTION HELPER
# ==========================================

def predict_pairs(nli, pairs):

    batch_fn = getattr(nli, "predict_batch", None)

    if callable(batch_fn):

        try:
            results = list(batch_fn(pairs))

            if len(results) != len(pairs):
                raise ValueError("Prediction count mismatch")

            return results

        except Exception as error:
            print("Batch inference failed:", error)
            print("Using individual predictions")

    return [
        nli.predict(premise, hypothesis)
        for premise, hypothesis in pairs
    ]


# ==========================================
# APPLY VERIFICATION THRESHOLD
# ==========================================

def get_stance(scores):

    label = max(scores, key=scores.get)

    if label == "neutral":
        return "neutral"

    if scores[label] < 0.75:
        return "neutral"

    return label


# ==========================================
# NLI AND FACT GUARD TEST
# ==========================================

def test_verification():

    print("\nLoading NLI model...")

    nli = models.nli

    start = time.perf_counter()

    raw_pairs = [
        (case["evidence"], case["claim"])
        for case in cases
    ]

    context_pairs = [
        (
            case["title"] + ". " + case["evidence"],
            case["claim"]
        )
        for case in cases
    ]

    raw_predictions = predict_pairs(nli, raw_pairs)

    context_predictions = predict_pairs(
        nli,
        context_pairs
    )

    raw_correct = 0
    context_correct = 0
    hybrid_correct = 0

    failed_tests = []

    for case, raw_scores, context_scores in zip(
        cases,
        raw_predictions,
        context_predictions
    ):

        expected = case["expected"]

        raw_label = get_stance(raw_scores)

        context_label = get_stance(context_scores)

        rule_result = compare_dated_event(
            case["claim"],
            case["evidence"]
        )

        rule_mapping = {
            "supports": "entailment",
            "contradicts": "contradiction",
            "neutral": "neutral"
        }

        hybrid_label = rule_mapping.get(
            rule_result,
            context_label
        )

        raw_pass = raw_label == expected

        context_pass = context_label == expected

        hybrid_pass = hybrid_label == expected

        raw_correct += int(raw_pass)
        context_correct += int(context_pass)
        hybrid_correct += int(hybrid_pass)

        print("\n" + "=" * 60)

        print("TEST:", case["name"])
        print("CLAIM:", case["claim"])
        print("TITLE:", case["title"])
        print("EVIDENCE:", case["evidence"])
        print("EXPECTED:", expected)

        print("\nRAW NLI:", raw_label)

        for label, score in raw_scores.items():
            print(f"  {label}: {score:.2%}")

        print("\nCONTEXT NLI:", context_label)

        for label, score in context_scores.items():
            print(f"  {label}: {score:.2%}")

        print("\nFACT GUARD RULE:", rule_result)
        print("HYBRID RESULT:", hybrid_label)

        print(
            "RAW NLI TEST:",
            "PASS" if raw_pass else "FAIL"
        )

        print(
            "CONTEXT NLI TEST:",
            "PASS" if context_pass else "FAIL"
        )

        if HAS_DATE_RULE:

            print(
                "HYBRID TEST:",
                "PASS" if hybrid_pass else "FAIL"
            )

        if not context_pass:
            failed_tests.append(case["name"])

    total = len(cases)

    print("\n" + "=" * 60)
    print("VERIFICATION SUMMARY")
    print("=" * 60)

    print("Total tests:", total)

    print(
        f"Raw NLI accuracy: "
        f"{raw_correct}/{total} "
        f"({raw_correct / total:.2%})"
    )

    print(
        f"Context NLI accuracy: "
        f"{context_correct}/{total} "
        f"({context_correct / total:.2%})"
    )

    if HAS_DATE_RULE:

        print(
            f"Hybrid accuracy: "
            f"{hybrid_correct}/{total} "
            f"({hybrid_correct / total:.2%})"
        )

    else:

        print(
            "Hybrid accuracy: NOT AVAILABLE "
            "(old Fact Guard version)"
        )

    print(
        f"Processing time: "
        f"{time.perf_counter() - start:.2f}s"
    )

    print("\nFAILED CONTEXT TESTS:")

    if failed_tests:

        for name in failed_tests:
            print("-", name)

    else:
        print("None")


# ==========================================
# DISTILBERT CLASSIFICATION TEST
# ==========================================

def test_distilbert():

    classification_cases = [
        (
            "Chandrayaan-3 was launched on July 14, 2023.",
            "REAL"
        ),
        (
            "Chandrayaan-3 was launched on July 14, 2020.",
            "FAKE"
        ),
        (
            "ISRO launched Chandrayaan-3 on July 14, 2023.",
            "REAL"
        ),
        (
            "India gained independence in 1947.",
            "REAL"
        ),
        (
            "India gained independence in 1950.",
            "FAKE"
        ),
        (
            "The Earth revolves around the Sun.",
            "REAL"
        ),
        (
            "The Sun revolves around the Earth.",
            "FAKE"
        ),
        (
            "The Titanic sank in 1912.",
            "REAL"
        ),
        (
            "The Titanic sank in 1925.",
            "FAKE"
        ),
        (
            "The Earth has five natural satellites.",
            "FAKE"
        )
    ]

    print("\nLoading DistilBERT...")

    classifier = models.distilbert

    start = time.perf_counter()

    correct = 0
    true_positive = 0
    true_negative = 0
    false_positive = 0
    false_negative = 0

    for claim, expected in classification_cases:

        result = classifier.predict(claim)

        prediction = str(
            result["prediction"]
        ).upper()

        passed = prediction == expected

        correct += int(passed)

        # FAKE is treated as the positive class.

        if expected == "FAKE":

            if prediction == "FAKE":
                true_positive += 1
            else:
                false_negative += 1

        elif expected == "REAL":

            if prediction == "REAL":
                true_negative += 1
            else:
                false_positive += 1

        print("\n" + "-" * 60)

        print("CLAIM:", claim)
        print("EXPECTED:", expected)
        print("PREDICTED:", prediction)

        for label, score in result["scores"].items():
            print(f"{label}: {score:.2%}")

        print(
            "RESULT:",
            "PASS" if passed else "FAIL"
        )

    total = len(classification_cases)

    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else 0
    )

    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative
        else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0
    )

    print("\n" + "=" * 60)
    print("DISTILBERT SUMMARY")
    print("=" * 60)

    print("Total tests:", total)
    print("Correct:", correct)
    print("Incorrect:", total - correct)

    print(f"Accuracy: {correct / total:.2%}")
    print(f"Precision: {precision:.2%}")
    print(f"Recall: {recall:.2%}")
    print(f"F1 Score: {f1:.2%}")

    print("\nCONFUSION MATRIX")

    print("True Positive:", true_positive)
    print("True Negative:", true_negative)
    print("False Positive:", false_positive)
    print("False Negative:", false_negative)

    print(
        f"\nProcessing time: "
        f"{time.perf_counter() - start:.2f}s"
    )

    print(
        "\nNote: These short factual claims are a "
        "diagnostic test, not a representative "
        "news classification dataset."
    )


# ==========================================
# RUN ALL TESTS
# ==========================================

if __name__ == "__main__":

    print("=" * 60)
    print("TRUTHLENS ACCURACY DIAGNOSTICS")
    print("=" * 60)

    print("Fact Guard location:", fact_guard.__file__)
    print("Structured date rules:", HAS_DATE_RULE)
    print("Context restoration:", HAS_CONTEXT_RULE)

    test_verification()

    test_distilbert()

    print("\n" + "=" * 60)
    print("ALL TESTS COMPLETED")
    print("=" * 60)
