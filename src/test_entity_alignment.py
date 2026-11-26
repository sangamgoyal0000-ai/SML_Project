
from fact_guard import evidence_entity_aligned

claim = "Chandrayaan-3 was launched on July 14, 2023."

cases = [
    (
        "Correct entity",
        "Chandrayaan-3 was launched on July 14, 2023.",
        "Chandrayaan-3 mission",
        True
    ),
    (
        "Unrelated satellite",
        "In 1975, we launched our first satellite "
        "Aryabhatta with the help of the Soviet Union.",
        "Chandrayaan-3 success",
        False
    ),
    (
        "Indirect reference",
        "The satellite was successfully launched "
        "on July 14, 2023.",
        "Chandrayaan-3 Fly-by",
        True
    ),
    (
        "Abbreviated entity",
        "CH-3 was launched on July 14, 2023.",
        "ISRO Tracks Chandrayaan-3 Module",
        True
    ),
    (
        "Different mission",
        "Chandrayaan-1 was launched in 2008.",
        "Chandrayaan-3 mission",
        False
    ),
    (
        "Same entity with incorrect date",
        "Chandrayaan-3 was launched on July 14, 2020.",
        "Chandrayaan-3 mission",
        True
    ),
    (
        "Missing year",
        "Chandrayaan-3 was launched on July 14.",
        "Chandrayaan-3 mission",
        True
    )
]

passed = 0

for name, sentence, title, expected in cases:

    actual = evidence_entity_aligned(
        claim,
        sentence,
        title
    )

    success = actual == expected

    if success:
        passed += 1

    print("-" * 60)
    print("Test:", name)
    print("Expected:", expected)
    print("Actual:", actual)
    print("Result:", "PASS" if success else "FAIL")

print("=" * 60)
print(f"Passed: {passed}/{len(cases)}")
print(f"Accuracy: {passed / len(cases) * 100:.2f}%")
