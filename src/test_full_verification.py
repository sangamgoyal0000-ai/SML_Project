
from models import TruthLensModels
from retriever import gather_evidence
from verify import analyze

claim = "Chandrayaan-3 was launched on July 14, 2023."

print("\nStarting TruthLens full verification...")
print("Claim:", claim)

models = TruthLensModels()

result = analyze(
    text=claim,
    nli_fn=models.nli.predict,
    evidence_fn=lambda q: gather_evidence(
        q,
        use_search=True,
        use_factcheck=False,
        use_rss=False
    ),
    max_nli=5
)

print("\n========== TRUTHLENS VERIFICATION ==========")
print("Claim:", result["claim"])
print("Verdict:", result["verdict"])
print("Confidence:", result["confidence"])

print("\nReasons:")
for reason in result["reasons"]:
    print("-", reason)

print("\nEvidence:")
for item in result["evidence"]:
    print("Title:", item["title"])
    print("Source:", item["domain"])
    print("Stance:", item["stance"])
    print("URL:", item["url"])
    print("-" * 50)

print("\nSignals:", result["signals"])
print("============================================")
