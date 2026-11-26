
from models import TruthLensModels

print("Starting TruthLens NLI test...")

models = TruthLensModels()

evidence = (
    "ISRO successfully launched Chandrayaan-3 "
    "on July 14, 2023, from Sriharikota, India."
)

claims = [
    "Chandrayaan-3 was launched on July 14, 2023.",
    "Chandrayaan-3 was launched on July 14, 2020.",
    "Chandrayaan-3 carried a rover."
]

for claim in claims:
    print("\n" + "=" * 50)
    print("Claim:", claim)

    result = models.nli.predict(
        premise=evidence,
        hypothesis=claim
    )

    print("Entailment:", round(result["entailment"], 4))
    print("Neutral:", round(result["neutral"], 4))
    print("Contradiction:", round(result["contradiction"], 4))

    print("Strongest relationship:", max(result, key=result.get))

print("\nNLI test completed!")
