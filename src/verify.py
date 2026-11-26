import re
import time
import math
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from sklearn.feature_extraction.text import (
    ENGLISH_STOP_WORDS
)
from url_extractor import (
    extract_article,
    extract_relevant_passages
)
from retriever import lookup_trust
from fact_guard import (
    relevant_sentences,
    compare_dated_event,
    build_contextual_premise,
    evidence_entity_aligned,
    extract_dates,
    numbered_entities,
    resolve_relative_date
)
# ==========================================
# CONFIGURATION
# ==========================================
VERIFIER_VERSION = "2026-11-24-r6-context"
MIN_RELEVANCE = 0.25
MIN_NLI_STANCE = 0.75
STRONG_NLI_STANCE = 0.90
MAX_CLAIMS = 3
MIN_CLAIM_WORDS = 3
MAX_CLAIM_WORDS = 100
MAX_NLI_SOURCES = 5
MAX_ARTICLE_ATTEMPTS = 10
MAX_PASSES_PER_SOURCE = 3
MAX_ARTICLE_PASSAGES = 6
EVIDENCE_WORKERS = 3
ARTICLE_WORKERS = 4
FETCH_FULL_ARTICLES = True
_ARTICLE_POOL = ThreadPoolExecutor(
    max_workers=ARTICLE_WORKERS
)
PRIMARY_DOMAINS = {
    "pib.gov.in",
    "mea.gov.in",
    "pmindia.gov.in",
    "isro.gov.in",
    "nasa.gov",
    "rbi.org.in",
    "eci.gov.in",
    "who.int"
}
# ==========================================
# TEXT NORMALIZATION
# ==========================================
def normalize_text(text):
    text = str(text or "")
    text = text.replace("₹", " INR ")
    text = text.replace("–", "-")
    text = text.replace("—", "-")
    text = text.replace("’", "'")
    text = re.sub(
        r"(?<=\d),(?=\d)",
        "",
        text
    )
    text = re.sub(
        r"\b(?:rupees|rs)\b\.?",
        "INR",
        text,
        flags=re.IGNORECASE
    )
    text = re.sub(
        r"\bcrores\b",
        "crore",
        text,
        flags=re.IGNORECASE
    )
    text = re.sub(
        r"\blakhs\b",
        "lakh",
        text,
        flags=re.IGNORECASE
    )
    return " ".join(text.split())
# ==========================================
# KEYWORDS AND RELEVANCE
# ==========================================
def keywords(text):
    words = re.findall(
        r"[a-z0-9]+",
        normalize_text(text).lower()
    )
    return {
        word
        for word in words
        if (
            word not in ENGLISH_STOP_WORDS
            or word in {"no", "not", "never"}
        )
        and (
            len(word) > 1
            or word.isdigit()
        )
    }
def coverage(claim_keywords, evidence_text):
    if not claim_keywords:
        return 0.0
    evidence_keywords = keywords(
        evidence_text
    )
    return (
        len(claim_keywords & evidence_keywords)
        / len(claim_keywords)
    )
# ==========================================
# CLAIM EXTRACTION
# ==========================================
def _sentences(text):
    return [
        sentence.strip()
        for sentence in re.split(
            r"(?<=[.!?])\s+|\n+",
            str(text).strip()
        )
        if sentence.strip()
    ]
def extract_claims(text, max_claims=MAX_CLAIMS):
    text = str(text or "").strip()
    if not text:
        return []
    max_claims = max(1, int(max_claims))
    candidates = []
    conversational_starts = (
        "well,",
        "okay,",
        "yeah,",
        "you know",
        "let me",
        "hello everyone",
        "welcome back",
        "thank you"
    )
    factual_verbs = {
        "announced", "launched", "confirmed",
        "reported", "approved", "released",
        "landed", "signed", "increased",
        "decreased", "won", "published",
        "discovered", "appointed",
        "introduced", "declared", "completed",
        "established", "founded", "died"
    }
    for index, sentence in enumerate(
        _sentences(text)
    ):
        sentence = " ".join(sentence.split())
        words = sentence.split()
        if not (
            MIN_CLAIM_WORDS
            <= len(words)
            <= MAX_CLAIM_WORDS
        ):
            continue
        if sentence.endswith("?"):
            continue
        if sentence.lower().startswith(
            conversational_starts
        ):
            continue
        score = 1.0
        if re.search(r"\d", sentence):
            score += 1.5
        entities = re.findall(
            r"\b[A-Z][a-z]{2,}\b",
            sentence
        )
        score += min(
            len(entities) * 0.25,
            1.5
        )
        sentence_words = set(
            re.findall(
                r"\b\w+\b",
                sentence.lower()
            )
        )
        if sentence_words & factual_verbs:
            score += 1.0
        candidates.append({
            "index": index,
            "claim": sentence,
            "score": score
        })
    candidates.sort(
        key=lambda item: item["score"],
        reverse=True
    )
    selected = []
    seen = set()
    for candidate in candidates:
        identity = normalize_text(
            candidate["claim"]
        ).lower()
        if identity in seen:
            continue
        seen.add(identity)
        selected.append(candidate)
        if len(selected) >= max_claims:
            break
    selected.sort(
        key=lambda item: item["index"]
    )
    return [
        item["claim"]
        for item in selected
    ]
def extract_claim(text, max_chars=300):
    claims = extract_claims(
        text,
        max_claims=1
    )
    return claims[0][:max_chars] if claims else ""
# ==========================================
# PARALLEL EVIDENCE RETRIEVAL
# ==========================================
def _retrieve_evidence(claims, evidence_fn):
    if not claims or not evidence_fn:
        return {}
    start = time.perf_counter()
    def retrieve(claim):
        try:
            return evidence_fn(claim) or []
        except Exception as error:
            print(
                "Evidence retrieval error:",
                repr(error),
                flush=True
            )
            return []
    if len(claims) == 1:
        results = [retrieve(claims[0])]
    else:
        with ThreadPoolExecutor(
            max_workers=min(
                EVIDENCE_WORKERS,
                len(claims)
            )
        ) as executor:
            results = list(
                executor.map(retrieve, claims)
            )
    print(
        f"Search retrieval: "
        f"{time.perf_counter() - start:.2f}s",
        flush=True
    )
    return dict(zip(claims, results))
# ==========================================
# FULL ARTICLE EXTRACTION
# ==========================================
def enrich_evidence(item, claim):
    item = item.copy()
    item["original_url"] = item.get("url")
    snippet = str(
        item.get("snippet") or ""
    ).strip()
    item["passages"] = [snippet] if snippet else []
    item["evidence_type"] = "snippet"
    if not FETCH_FULL_ARTICLES:
        return item
    if not item.get("trusted"):
        return item
    url = item.get("url")
    if not url:
        return item
    try:
        article = extract_article(url)
        final_url = article.get(
            "final_url", url
        )
        domain, trust, factchecker = lookup_trust(
            final_url
        )
        if trust <= 0:
            return item
        article_text = article.get("text", "")
        passages = extract_relevant_passages(
            article_text,
            claim,
            max_passages=MAX_ARTICLE_PASSAGES
        )
        relevant_passages = [
            passage["text"]
            for passage in passages
            if passage.get("relevance", 0)
            >= MIN_RELEVANCE
        ]
        if relevant_passages:
            item["passages"] = relevant_passages
            item["evidence_type"] = "full_article"
            item["article_title"] = (
                article.get("title")
                or item.get("title", "")
            )
            # Only the extractor's date can anchor relative expressions.
            item["extracted_publication_date"] = article.get("date")
            item["article_date"] = (
                article.get("date")
                or item.get("date")
            )
            item["url"] = final_url
            item["domain"] = domain
            item["trust"] = trust
            item["is_factchecker"] = factchecker
            print(
                f"Full article extracted: {domain}",
                flush=True
            )
    except Exception as error:
        print(
            f"Using snippet for "
            f"{item.get('domain', '')}: {error}",
            flush=True
        )
    return item
# ==========================================
# EVIDENCE SELECTION
# ==========================================
def select_evidence(claim, items, max_nli, excluded_domains=()):
    if max_nli <= 0:
        return []
    claim_words = keywords(claim)
    candidates = []
    for original in items:
        if not original.get("trusted"):
            continue
        item = original.copy()
        title = str(item.get("title") or "")
        snippet = str(item.get("snippet") or "")
        relevance = coverage(
            claim_words,
            title + " " + snippet
        )
        if relevance < MIN_RELEVANCE:
            continue
        item["relevance"] = relevance
        item["selection_score"] = (
            0.8 * relevance
            + 0.2 * float(item.get("trust") or 0)
            + 0.25 * primary_scope_matches(item.get("domain", ""), claim)
        )
        candidates.append(item)
    candidates.sort(
        key=lambda item: item["selection_score"],
        reverse=True
    )
    selected = []
    seen_domains = set(excluded_domains)
    for item in candidates:
        identity = (
            item.get("domain")
            or item.get("url")
        )
        if not identity:
            continue
        if identity in seen_domains:
            continue
        seen_domains.add(identity)
        selected.append(item)
        if len(selected) >= max_nli:
            break
    futures = [
        _ARTICLE_POOL.submit(
            enrich_evidence,
            item,
            claim
        )
        for item in selected
    ]
    enriched = []
    for item, future in zip(selected, futures):
        try:
            enriched.append(future.result())
        except Exception as error:
            print(
                "Article enrichment warning:",
                repr(error),
                flush=True
            )
            enriched.append(item)
    return enriched
# ==========================================
# FACT GUARD AND CONTEXT PREPARATION
# ==========================================
def prepare_source_pairs(claim, item):
    # Search snippets (including fact-check claim text) are discovery
    # material, not decisive evidence. Never fall back to them here.
    if item.get("evidence_type") != "full_article":
        print("Fact Guard: Search snippet excluded", flush=True)
        return []
    passages = item.get("passages") or []
    if not passages:
        return []
    title = (
        item.get("article_title")
        or item.get("title")
        or ""
    )
    claim_words = keywords(claim)
    prepared = []
    seen = set()
    for passage in passages[:MAX_ARTICLE_PASSAGES]:
        sentences = relevant_sentences(
            claim,
            str(passage or ""),
            limit=3,
            title=title
        )
        for sentence in sentences:
            sentence = normalize_text(sentence)
            if not sentence:
                continue
            if sentence.lower().rstrip(".!? ") in seen:
                continue
            seen.add(sentence.lower().rstrip(".!? "))
            if not evidence_entity_aligned(claim, sentence, title):
                continue
            # Keep original passage for UI; use resolved text only in NLI.
            contextual_sentence, resolved_date = sentence, None
            if extract_dates(claim):
                contextual_sentence, resolved_date = resolve_relative_date(
                    sentence, item.get("extracted_publication_date")
                )
            premise = build_contextual_premise(
                claim, contextual_sentence, title
            )
            relevance = coverage(
                claim_words,
                premise
            )
            if relevance < MIN_RELEVANCE:
                continue
            rule_result = compare_dated_event(
                claim,
                sentence
            )
            # Missing dates are not contradictions (nor full support).
            # The headline/publication date alone cannot fill this gap.
            if extract_dates(claim) and not extract_dates(contextual_sentence):
                rule_result = "neutral"
            ranking_score = relevance
            if rule_result == "neutral":
                ranking_score -= 0.20
            elif extract_dates(claim) and extract_dates(contextual_sentence):
                ranking_score += 0.15
            prepared.append({
                "passage": sentence,
                "premise": premise,
                "hypothesis": normalize_text(claim),
                "relevance": relevance,
                "ranking_score": ranking_score,
                "rule_result": rule_result,
                "resolved_date": resolved_date
            })
    prepared.sort(
        key=lambda pair: pair["ranking_score"],
        reverse=True
    )
    prepared = prepared[:MAX_PASSES_PER_SOURCE]
    print(
        f"Fact Guard | {item.get('domain', '')} | "
        f"Accepted sentences: {len(prepared)}",
        flush=True
    )
    return prepared
# ==========================================
# BATCH NLI INFERENCE
# ==========================================
def run_nli_predictions(pairs, nli_fn):
    if not pairs:
        return []
    start = time.perf_counter()
    batch_predict = getattr(
        nli_fn,
        "batch",
        None
    )
    predictions = None
    if callable(batch_predict):
        try:
            predictions = list(
                batch_predict(pairs)
            )
            if len(predictions) != len(pairs):
                raise ValueError(
                    "NLI prediction count mismatch"
                )
            print(
                f"Batch NLI: {len(pairs)} pairs",
                flush=True
            )
        except Exception as error:
            print(
                "Batch inference failed:",
                repr(error),
                flush=True
            )
            predictions = None
    if predictions is None:
        predictions = []
        for premise, hypothesis in pairs:
            try:
                predictions.append(
                    nli_fn(premise, hypothesis)
                )
            except Exception as error:
                print(
                    "NLI error:",
                    repr(error),
                    flush=True
                )
                predictions.append(None)
    print(
        f"NLI inference: "
        f"{time.perf_counter() - start:.2f}s",
        flush=True
    )
    return predictions
# ==========================================
# VALIDATE NLI SCORES
# ==========================================
def valid_nli_result(result):
    if not isinstance(result, dict):
        return False
    required = {
        "entailment",
        "neutral",
        "contradiction"
    }
    if not required.issubset(result):
        return False
    try:
        values = [
            float(result[key])
            for key in required
        ]
        return (
            all(
                math.isfinite(value)
                and 0 <= value <= 1
                for value in values
            )
            and abs(sum(values) - 1.0) < 0.02
        )
    except (TypeError, ValueError):
        return False
# ==========================================
# HYBRID PASSAGE EVALUATION
# ==========================================
def evaluate_passage(pair, probabilities):
    rule_result = pair.get("rule_result")
    scores = None
    if valid_nli_result(probabilities):
        scores = {
            key: float(probabilities[key])
            for key in (
                "entailment",
                "contradiction",
                "neutral"
            )
        }
    # Direct structured support.
    if rule_result == "supports":
        return {
            "pair": pair,
            "stance": "supports",
            "score": 1.0,
            "method": "structured_date_match",
            "scores": scores
        }
    # A missing year does not contradict
    # a complete dated claim.
    if rule_result == "neutral":
        return {
            "pair": pair,
            "stance": "neutral",
            "score": 0.0,
            "method": "incomplete_date",
            "scores": scores
        }
    if scores is None:
        return None
    label = max(
        scores,
        key=scores.get
    )
    score = scores[label]
    if (
        label == "entailment"
        and score >= MIN_NLI_STANCE
    ):
        stance = "supports"
    elif (
        label == "contradiction"
        and score >= MIN_NLI_STANCE
    ):
        stance = "contradicts"
    else:
        stance = "neutral"
    # An inferred weekday is useful context, but not strong enough to
    # establish a contradiction when the model still disagrees.
    if stance == "contradicts" and pair.get("resolved_date"):
        return {
            "pair": pair, "stance": "neutral", "score": 0.0,
            "method": "relative_date_uncertainty", "scores": scores
        }
    return {
        "pair": pair,
        "stance": stance,
        "score": score,
        "method": "nli",
        "scores": scores
    }
# ==========================================
# EVALUATE INDIVIDUAL SOURCES
# ==========================================
def evaluate_source(item, prepared, predictions):
    title = (
        item.get("article_title")
        or item.get("title")
        or ""
    )
    evaluated = []
    for pair, probabilities in zip(
        prepared,
        predictions
    ):
        result = evaluate_passage(
            pair,
            probabilities
        )
        if result is not None:
            evaluated.append(result)
    if not evaluated:
        return None
    supporting = [
        result
        for result in evaluated
        if result["stance"] == "supports"
    ]
    contradicting = [
        result
        for result in evaluated
        if result["stance"] == "contradicts"
    ]
    best_support = (
        max(
            supporting,
            key=lambda result: result["score"]
        )
        if supporting else None
    )
    best_contradiction = (
        max(
            contradicting,
            key=lambda result: result["score"]
        )
        if contradicting else None
    )
    if best_support and best_contradiction:
        stance = "mixed"
        chosen = max(
            [best_support, best_contradiction],
            key=lambda result: result["score"]
        )
        passage = (
            best_support["pair"]["passage"]
            + "\n"
            + best_contradiction["pair"]["passage"]
        )
    elif best_support:
        stance = "supports"
        chosen = best_support
        passage = chosen["pair"]["passage"]
    elif best_contradiction:
        stance = "contradicts"
        chosen = best_contradiction
        passage = chosen["pair"]["passage"]
    else:
        stance = "neutral"
        chosen = max(
            evaluated,
            key=lambda result: result["score"]
        )
        passage = chosen["pair"]["passage"]
    relevance = chosen["pair"]["relevance"]
    # Preserve actual model probabilities.
    # Do not fabricate NLI scores for rules.
    nli_scores = {label: round(value, 4) for label, value in
                  (chosen["scores"] or {}).items()}
    print(
        f"Evidence | {item.get('domain', '')} | "
        f"Stance: {stance} | "
        f"Method: {chosen['method']} | "
        f"Score: {chosen['score']:.3f}",
        flush=True
    )
    return {
        "title": title,
        "url": item.get("url", ""),
        "domain": item.get("domain", ""),
        "date": (
            item.get("article_date")
            or item.get("date")
        ),
        "relevance": round(relevance, 3),
        "stance": stance,
        # This is a decision strength,
        # not a factual probability.
        "stance_score": round(
            chosen["score"], 4
        ),
        "verification_method": chosen["method"],
        "rule_based": (
            chosen["method"] != "nli"
        ),
        "trust": float(
            item.get("trust") or 0
        ),
        "factcheck": item.get(
            "is_factchecker", False
        ),
        "evidence_type": item.get(
            "evidence_type", "snippet"
        ),
        "passage": passage,
        "nli_scores": nli_scores,
        "passage_results": [
            {
                "passage": result["pair"]["passage"],
                "premise": result["pair"].get("premise"),
                "resolved_date": result["pair"].get("resolved_date"),
                "stance": result["stance"],
                "method": result["method"],
                "score": round(result["score"], 4),
                "nli_scores": result["scores"]
            }
            for result in evaluated
        ]
    }
# ==========================================
# DUPLICATE EVIDENCE DETECTION
# ==========================================
def duplicate_passage(passage, existing_passages):
    normalized = normalize_text(
        passage
    ).lower()
    if not normalized:
        return False
    for existing in existing_passages:
        if normalized == existing:
            return True
        if min(
            len(normalized),
            len(existing)
        ) < 80:
            continue
        similarity = SequenceMatcher(
            None,
            normalized,
            existing,
            autojunk=False
        ).ratio()
        if similarity >= 0.90:
            return True
    return False
# ==========================================
# EVIDENCE WEIGHT
# ==========================================
def evidence_weight(item):
    quality = (
        1.0
        if item["evidence_type"] == "full_article"
        else 0.7
    )
    return (
        item["trust"]
        * item["relevance"]
        * item["stance_score"]
        * quality
    )
# ==========================================
# PRIMARY SOURCE VALIDATION
# ==========================================
def is_primary_source(domain):
    domain = str(domain or "").lower()
    return any(
        domain == primary
        or domain.endswith("." + primary)
        for primary in PRIMARY_DOMAINS
    )
def primary_scope_matches(domain, claim):
    # Authority is topic-specific, not a blanket truth guarantee.
    scopes = {
        "isro.gov.in": r"\b(?:isro|chandrayaan|gaganyaan|aditya-l1|mangalyaan)\b",
        "nasa.gov": r"\b(?:nasa|apollo|artemis)\b",
        "rbi.org.in": r"\b(?:rbi|reserve bank of india)\b",
        "eci.gov.in": r"\b(?:eci|election commission of india)\b",
        "who.int": r"\b(?:who|world health organization)\b",
    }
    return any((domain == d or str(domain).endswith("." + d))
               and re.search(pattern, claim, re.I)
               for d, pattern in scopes.items())


def sufficient_evidence(items, claim=""):
    items = [item for item in items if item.get("evidence_type") == "full_article"]
    domains = {
        item["domain"]
        for item in items
        if item.get("domain")
    }
    if len(domains) >= 2:
        return True
    for item in items:
        if (
            is_primary_source(item.get("domain"))
            and item["stance_score"] >= STRONG_NLI_STANCE
            and item["relevance"] >= 0.5
            and item["evidence_type"] == "full_article"
            and primary_scope_matches(item.get("domain"), claim)
            and (not extract_dates(claim) or extract_dates(item.get("passage", "")))
        ):
            return True
    return False
# ==========================================
# VERIFY A SINGLE CLAIM
# ==========================================
def _verify_one_claim(
    claim,
    nli_fn,
    evidence_fn,
    max_nli
):
    max_nli = max(
        1,
        min(int(max_nli), MAX_NLI_SOURCES)
    )
    items = (
        evidence_fn(claim)
        if evidence_fn else []
    ) or []
    selected = []
    all_pairs = []
    rejected_sources = 0
    evidence_out = []
    seen_domains = set()
    seen_passages = []
    attempted_urls = set()
    # One bounded fallback round, using already retrieved candidates.
    for attempt in range(3):
        if len(selected) >= MAX_ARTICLE_ATTEMPTS:
            break
        remaining = [item for item in items
                     if item.get("url") not in attempted_urls]
        decisive_domains = {e["domain"] for e in evidence_out if e["stance"] != "neutral"}
        batch = select_evidence(claim, remaining, min(max_nli, MAX_ARTICLE_ATTEMPTS-len(selected)),
                                excluded_domains=decisive_domains)
        if not batch:
            break
        selected.extend(batch)
        pairs = []
        groups = []
        for item in batch:
            attempted_urls.add(item.get("url"))
            attempted_urls.add(item.get("original_url"))
            # Track original URL too, in case extraction redirected.
            prepared = prepare_source_pairs(claim, item)
            if not prepared:
                rejected_sources += 1
                continue
            start_index = len(pairs)
            pairs.extend((p["premise"], p["hypothesis"]) for p in prepared)
            groups.append((item, prepared, start_index, len(pairs)))
        predictions = run_nli_predictions(pairs, nli_fn)
        all_pairs.extend(pairs)
        for item, prepared, first, last in groups:
            identity = item.get("domain") or item.get("url")
            if identity in decisive_domains:
                continue
            result = evaluate_source(item, prepared, predictions[first:last])
            if result is None:
                continue
            passage = result.get("passage", "")
            if duplicate_passage(passage, seen_passages):
                continue
            seen_passages.append(normalize_text(passage).lower())
            seen_domains.add(identity)
            decisive_domains.add(identity) if result["stance"] != "neutral" else None
            evidence_out = [e for e in evidence_out if e["domain"] != identity or e["stance"] != "neutral"]
            evidence_out.append(result)
        supporting = [e for e in evidence_out if e["stance"] == "supports"]
        contradicting = [e for e in evidence_out if e["stance"] == "contradicts"]
        if sufficient_evidence(supporting, claim) or sufficient_evidence(contradicting, claim):
            break
        if any(e["stance"] == "mixed" for e in evidence_out) or (supporting and contradicting):
            break
    # --------------------------------------
    # GROUP EVIDENCE
    # --------------------------------------
    supporting = [
        item
        for item in evidence_out
        if item["stance"] == "supports"
    ]
    contradicting = [
        item
        for item in evidence_out
        if item["stance"] == "contradicts"
    ]
    mixed = [
        item
        for item in evidence_out
        if item["stance"] == "mixed"
    ]
    supporting_sources = len(supporting)
    contradicting_sources = len(contradicting)
    counted = (
        supporting_sources
        + contradicting_sources
    )
    structured_support = [
        item
        for item in supporting
        if item.get("verification_method")
        == "structured_date_match"
    ]
    support_weight = sum(
        evidence_weight(item)
        for item in supporting
    )
    contradiction_weight = sum(
        evidence_weight(item)
        for item in contradicting
    )
    total_signal = (
        support_weight
        + contradiction_weight
    )
    net = (
        (support_weight - contradiction_weight)
        / total_signal
        if total_signal > 0
        else None
    )
    # --------------------------------------
    # FINAL FACTUAL VERDICT
    # --------------------------------------
    if not evidence_out:
        verdict = "UNVERIFIED"
        reasons = [
            "No usable trusted evidence "
            "could be evaluated."
        ]
    elif mixed or (
        supporting_sources > 0
        and contradicting_sources > 0
    ):
        verdict = "MIXED EVIDENCE"
        reasons = [
            "Retrieved evidence contains "
            "conflicting factual signals."
        ]
    elif counted == 0:
        verdict = "INCONCLUSIVE"
        reasons = [
            "Relevant evidence was found, "
            "but it did not establish "
            "whether the claim is true or false."
        ]
    elif sufficient_evidence(supporting, claim):
        verdict = "LIKELY TRUE"
        reasons = [
            f"{supporting_sources} trusted "
            f"source(s) support the claim."
        ]
    elif sufficient_evidence(contradicting, claim):
        verdict = "LIKELY FALSE OR MISLEADING"
        reasons = [
            f"{contradicting_sources} trusted "
            f"source(s) contradict the claim."
        ]
    else:
        verdict = "INCONCLUSIVE"
        reasons = [
            "Some evidence was found, "
            "but additional corroboration "
            "is required."
        ]
    # --------------------------------------
    # EXPLAIN STRUCTURED MATCHES
    # --------------------------------------
    sufficiency_basis = "none"
    if verdict in {"LIKELY TRUE", "LIKELY FALSE OR MISLEADING"}:
        decisive = supporting if verdict == "LIKELY TRUE" else contradicting
        sufficiency_basis = "multiple_domains" if len({e["domain"] for e in decisive}) >= 2 else "scoped_primary_source"
        reasons.append("Sufficiency basis: " + sufficiency_basis)
    if structured_support:
        reasons.append(
            f"{len(structured_support)} source(s) "
            f"contain an explicit matching "
            f"subject, event and complete date."
        )
    full_article_count = sum(
        item["evidence_type"] == "full_article"
        for item in evidence_out
    )
    reasons.append(
        f"Evaluated {len(evidence_out)} source(s), "
        f"including {full_article_count} "
        f"full article(s)."
    )
    if rejected_sources:
        reasons.append(
            f"Fact Guard excluded "
            f"{rejected_sources} source(s) "
            f"without sufficiently aligned evidence."
        )
    selected_urls = {
        item.get("url")
        for item in selected
    }
    other_results = [
        item
        for item in items
        if item.get("url") not in selected_urls
    ][:10]
    return {
        "claim": claim,
        "verifier_version": VERIFIER_VERSION,
        "sufficiency_basis": sufficiency_basis,
        "verdict": verdict,
        "confidence": None,
        "reasons": reasons,
        "evidence": evidence_out,
        "other_results": other_results,
        "signals": {
            "net_evidence": net,
            "sources_used": counted,
            "supporting_sources":
                supporting_sources,
            "contradicting_sources":
                contradicting_sources,
            "mixed_sources": len(mixed),
            "full_article_sources":
                full_article_count,
            "sources_evaluated":
                len(evidence_out),
            "nli_pairs": len(all_pairs),
            "rejected_sources":
                rejected_sources,
            "structured_support_sources":
                len(structured_support)
        }
    }
# ==========================================
# OPTIONAL MODEL SIGNALS
# ==========================================
def optional_signal(fn, text):
    if fn is None:
        return None
    try:
        value = fn(text)
        if value is None:
            return None
        value = float(value)
        if not math.isfinite(value):
            return None
        return value
    except Exception as error:
        print(
            "Optional model warning:",
            repr(error),
            flush=True
        )
        return None
# ==========================================
# MAIN ANALYSIS FUNCTION
# ==========================================
def analyze(
    text,
    nli_fn,
    evidence_fn=None,
    style_fn=None,
    ai_fn=None,
    baseline_fn=None,
    max_nli=5
):
    start = time.perf_counter()
    clean = str(text or "").strip()
    claims = extract_claims(
        clean,
        max_claims=MAX_CLAIMS
    )
    max_nli = max(
        1,
        min(int(max_nli), MAX_NLI_SOURCES)
    )
    print(
        f"\nExtracted {len(claims)} claim(s)",
        flush=True
    )
    for index, claim in enumerate(claims):
        print(
            f"Claim {index + 1}: {claim}",
            flush=True
        )
    # --------------------------------------
    # RETRIEVE EVIDENCE
    # --------------------------------------
    evidence_map = _retrieve_evidence(
        claims,
        evidence_fn
    )
    claim_results = []
    verification_start = time.perf_counter()
    # --------------------------------------
    # VERIFY SELECTED CLAIMS
    # --------------------------------------
    for claim in claims:
        result = _verify_one_claim(
            claim=claim,
            nli_fn=nli_fn,
            evidence_fn=lambda c: evidence_map.get(c, []),
            max_nli=max_nli
        )
        claim_results.append(result)
    print(
        f"Article and NLI verification: "
        f"{time.perf_counter() - verification_start:.2f}s",
        flush=True
    )
    # --------------------------------------
    # OVERALL VERDICT
    # --------------------------------------
    if not claim_results:
        verdict = "UNVERIFIED"
    elif len(claim_results) == 1:
        verdict = claim_results[0]["verdict"]
    else:
        verdict = "MULTIPLE CLAIMS ANALYZED"
    evidence_out = []
    other_results = []
    reasons = []
    support_total = 0
    contradiction_total = 0
    article_total = 0
    nli_total = 0
    evaluated_total = 0
    rejected_total = 0
    structured_total = 0
    for result in claim_results:
        evidence_out.extend(
            result["evidence"]
        )
        other_results.extend(
            result["other_results"]
        )
        signals = result["signals"]
        support_total += signals[
            "supporting_sources"
        ]
        contradiction_total += signals[
            "contradicting_sources"
        ]
        article_total += signals[
            "full_article_sources"
        ]
        nli_total += signals[
            "nli_pairs"
        ]
        evaluated_total += signals[
            "sources_evaluated"
        ]
        rejected_total += signals[
            "rejected_sources"
        ]
        structured_total += signals[
            "structured_support_sources"
        ]
        reasons.append(
            f"{result['claim'][:100]}: "
            f"{result['verdict']}"
        )
    if not claim_results:
        reasons.append(
            "No suitable factual claim "
            "could be extracted."
        )
    elif len(claim_results) > 1:
        reasons.insert(
            0,
            "Selected claims were evaluated "
            "independently."
        )
    # --------------------------------------
    # SECONDARY CLASSIFICATION SIGNALS
    # --------------------------------------
    style_p = optional_signal(
        style_fn,
        clean
    )
    ai_p = optional_signal(
        ai_fn,
        clean[:2000]
    )
    baseline_p = optional_signal(
        baseline_fn,
        clean
    )
    if ai_p is not None and ai_p > 0.8:
        reasons.append(
            "The writing resembles AI-generated "
            "content. This does not establish "
            "whether its claims are true."
        )
    # --------------------------------------
    # COMBINED EVIDENCE SIGNAL
    # --------------------------------------
    nets = [
        result["signals"]["net_evidence"]
        for result in claim_results
        if result["signals"]["net_evidence"]
        is not None
    ]
    net = (
        sum(nets) / len(nets)
        if nets else None
    )
    elapsed = time.perf_counter() - start
    print(
        f"Final verdict: {verdict}",
        flush=True
    )
    print(
        f"Fact Guard rejected sources: "
        f"{rejected_total}",
        flush=True
    )
    print(
        f"Structured date matches: "
        f"{structured_total}",
        flush=True
    )
    print(
        f"Total NLI pairs: {nli_total}",
        flush=True
    )
    print(
        f"Total verification time: "
        f"{elapsed:.2f}s",
        flush=True
    )
    # --------------------------------------
    # FINAL API RESPONSE
    # --------------------------------------
    return {
        "verifier_version": VERIFIER_VERSION,
        "verdict": verdict,
        "confidence": None,
        "claim": (
            claims[0] if claims else ""
        ),
        "claims": claims,
        "claim_results": claim_results,
        "reasons": reasons,
        "evidence": evidence_out,
        "other_results": other_results[:10],
        "signals": {
            "style_p_fake": style_p,
            "baseline_p_fake": baseline_p,
            "ai_p": ai_p,
            "net_evidence": net,
            "sources_used": (
                support_total
                + contradiction_total
            ),
            "supporting_sources":
                support_total,
            "contradicting_sources":
                contradiction_total,
            "full_article_sources":
                article_total,
            "sources_evaluated":
                evaluated_total,
            "nli_pairs":
                nli_total,
            "rejected_sources":
                rejected_total,
            "structured_support_sources":
                structured_total
        }
    }
