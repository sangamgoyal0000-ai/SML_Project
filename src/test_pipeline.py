
import time
import traceback

import verify
import retriever
import fact_guard

from url_extractor import extract_article
from retriever import gather_evidence, lookup_trust
from verify import prepare_source_pairs, enrich_evidence


claim = "Chandrayaan-3 was launched on July 14, 2023."

print("=" * 60)
print("TRUTHLENS PIPELINE DIAGNOSTICS")
print("=" * 60)

print("Verifier:", verify.__file__)
print("Retriever:", retriever.__file__)
print("Fact Guard:", fact_guard.__file__)

print(
    "Verifier version:",
    getattr(verify, "VERIFIER_VERSION", "Unknown")
)

# TEST 1: SEARCH RETRIEVAL

print("\nTEST 1: SEARCH RETRIEVAL")

start = time.perf_counter()
results = []

try:
    results = gather_evidence(claim)

    print("Total results:", len(results))

    trusted = [
        item for item in results
        if item.get("trusted")
    ]

    print("Trusted results:", len(trusted))

    for item in results[:15]:
        print("\nTitle:", item.get("title"))
        print("Domain:", item.get("domain"))
        print("Trusted:", item.get("trusted"))
        print("URL:", item.get("url"))

except Exception:
    traceback.print_exc()

print("Search time:", time.perf_counter() - start)


# TEST 2: DIRECT ARTICLE EXTRACTION

print("\nTEST 2: DIRECT ARTICLE EXTRACTION")

url = "https://www.isro.gov.in/Chandrayaan_3_Fly_by.html"

try:
    article = extract_article(url)

    print("Extraction successful")
    print("Title:", article.get("title"))
    print("Word count:", article.get("word_count"))
    print("Text preview:", article.get("text", "")[:1500])

except Exception:
    traceback.print_exc()


# TEST 3: EVIDENCE PREPARATION

print("\nTEST 3: EVIDENCE PREPARATION")

try:
    domain, trust, factchecker = lookup_trust(url)

    item = {
        "title": "Chandrayaan-3 Fly-by",
        "url": url,
        "domain": domain,
        "trusted": trust > 0,
        "trust": trust,
        "is_factchecker": factchecker,
        "kind": "web",
        "snippet": ""
    }

    enriched = enrich_evidence(item, claim)

    print("Evidence type:", enriched.get("evidence_type"))
    print("Passages:", len(enriched.get("passages", [])))

    pairs = prepare_source_pairs(claim, enriched)

    print("Accepted NLI pairs:", len(pairs))

    for pair in pairs:
        print("\nPassage:", pair.get("passage"))
        print("Premise:", pair.get("premise"))
        print("Relevance:", pair.get("relevance"))
        print("Rule:", pair.get("rule_result"))

except Exception:
    traceback.print_exc()


# TEST 4: PRODUCTION EVIDENCE SELECTION

print("\nTEST 4: PRODUCTION EVIDENCE SELECTION")

try:
    selected = verify.select_evidence(claim, results, 5)

    print("Selected sources:", len(selected))

    for item in selected:
        print("\nDomain:", item.get("domain"))
        print("Evidence type:", item.get("evidence_type"))

        pairs = prepare_source_pairs(claim, item)

        print("Accepted pairs:", len(pairs))

except Exception:
    traceback.print_exc()

print("\n" + "=" * 60)
print("DIAGNOSTICS COMPLETED")
print("=" * 60)
