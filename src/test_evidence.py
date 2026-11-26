
from retriever import gather_evidence

claim = "India successfully launched Chandrayaan-3 on July 14 2023"

print("=" * 60)
print("TRUTHLENS EVIDENCE RETRIEVAL TEST")
print("=" * 60)

print("Claim:", claim)

results = gather_evidence(
    claim,
    use_search=True,
    use_factcheck=False,
    use_rss=False
)

trusted = [
    item for item in results
    if item["trusted"]
]

print("\nTotal results:", len(results))
print("Trusted results:", len(trusted))

for item in trusted[:10]:
    print("\nTitle:", item["title"])
    print("Source:", item["domain"])
    print("URL:", item["url"])
    print("Snippet:", item["snippet"][:300])
    print("-" * 50)

if trusted:
    print("\nSUCCESS: Trusted evidence retrieved!")
else:
    print("\nUNVERIFIED: No trusted evidence retrieved.")
    print("This does NOT mean the claim is false.")
