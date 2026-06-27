import sys
import os
import json
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "app"))

from extractor import extract_summary

TEST_CASES = [
    {
        "transcript": "John said we need to submit the Q3 report by Friday. Sarah will handle the financial section by Wednesday. Mike will review the marketing budget by Thursday.",
        "expected_action_items": ["submit Q3 report", "financial section", "marketing budget"],
        "expected_owners": ["John", "Sarah", "Mike"]
    },
    {
        "transcript": "The team decided to launch the product in August. Alice will prepare the launch plan by next Monday. Bob will coordinate with the design team this week.",
        "expected_action_items": ["launch plan", "coordinate with design"],
        "expected_owners": ["Alice", "Bob"]
    },
    {
        "transcript": "We need to hire 3 engineers by end of quarter. David will post the job descriptions tomorrow. Emma will schedule interviews for next week.",
        "expected_action_items": ["post job descriptions", "schedule interviews"],
        "expected_owners": ["David", "Emma"]
    },
    {
        "transcript": "The client presentation is on Tuesday. Sarah will prepare the slides by Monday morning. John will send the agenda to the client today.",
        "expected_action_items": ["prepare slides", "send agenda"],
        "expected_owners": ["Sarah", "John"]
    },
    {
        "transcript": "Budget review shows overspending in Q2. Finance team will prepare a cost reduction plan by Friday. All department heads must submit expense reports by Wednesday.",
        "expected_action_items": ["cost reduction plan", "expense reports"],
        "expected_owners": ["Finance team", "department heads"]
    }
]


def evaluate():
    print("Running evaluation on 5 test meetings...\n")
    print("=" * 60)

    total_action_precision = []
    total_action_recall    = []
    total_owner_precision  = []
    total_owner_recall     = []

    for i, test in enumerate(TEST_CASES):
        print(f"Test {i+1}: ", end="")

        result = extract_summary(test["transcript"])
        extracted_items  = [a["task"].lower()  for a in result.get("action_items", [])]
        extracted_owners = [a["owner"].lower() for a in result.get("action_items", [])]
        expected_items   = [e.lower() for e in test["expected_action_items"]]
        expected_owners  = [e.lower() for e in test["expected_owners"]]

        action_hits = sum(
            1 for exp in expected_items
            if any(exp in ext or ext in exp for ext in extracted_items)
        )
        owner_hits = sum(
            1 for exp in expected_owners
            if any(exp in ext or ext in exp for ext in extracted_owners)
        )

        a_precision = action_hits / len(extracted_items)  if extracted_items  else 0
        a_recall    = action_hits / len(expected_items)   if expected_items   else 0
        o_precision = owner_hits  / len(extracted_owners) if extracted_owners else 0
        o_recall    = owner_hits  / len(expected_owners)  if expected_owners  else 0

        total_action_precision.append(a_precision)
        total_action_recall.append(a_recall)
        total_owner_precision.append(o_precision)
        total_owner_recall.append(o_recall)

        print(f"Action P={a_precision:.0%} R={a_recall:.0%} | Owner P={o_precision:.0%} R={o_recall:.0%}")

    print("=" * 60)
    avg_ap = sum(total_action_precision) / len(total_action_precision)
    avg_ar = sum(total_action_recall)    / len(total_action_recall)
    avg_op = sum(total_owner_precision)  / len(total_owner_precision)
    avg_or = sum(total_owner_recall)     / len(total_owner_recall)

    action_f1 = 2 * avg_ap * avg_ar / (avg_ap + avg_ar) if (avg_ap + avg_ar) > 0 else 0
    owner_f1  = 2 * avg_op * avg_or  / (avg_op + avg_or)  if (avg_op + avg_or)  > 0 else 0

    print(f"\nAction Item Extraction:")
    print(f"  Precision : {avg_ap:.0%}")
    print(f"  Recall    : {avg_ar:.0%}")
    print(f"  F1 Score  : {action_f1:.0%}")

    print(f"\nOwner Attribution:")
    print(f"  Precision : {avg_op:.0%}")
    print(f"  Recall    : {avg_or:.0%}")
    print(f"  F1 Score  : {owner_f1:.0%}")

    print("\n" + "=" * 60)
    print("SUMMARY FOR README:")
    print(f"  Action item extraction F1: {action_f1:.0%}")
    print(f"  Owner attribution F1     : {owner_f1:.0%}")

    results = {
        "action_precision": f"{avg_ap:.0%}",
        "action_recall":    f"{avg_ar:.0%}",
        "action_f1":        f"{action_f1:.0%}",
        "owner_precision":  f"{avg_op:.0%}",
        "owner_recall":     f"{avg_or:.0%}",
        "owner_f1":         f"{owner_f1:.0%}"
    }

    with open("evals/results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nResults saved to evals/results.json")

if __name__ == "__main__":
    evaluate()