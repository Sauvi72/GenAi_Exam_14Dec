"""CLI entrypoint for running the University Academic & Hostel Policy Advisor RAG."""

import argparse
import json
from rag import answer

ASSESSMENT_QUESTIONS = [
    (
        "Q1",
        "I have 72% attendance this semester. How many attendance marks will I receive, and am I eligible to appear for the final examination?",
    ),
    (
        "Q2",
        "Within how many days after recovery must a student submit supporting documents for Medical Leave? What happens if the documents are submitted after this period?",
    ),
    (
        "Q3",
        "What is the monthly subscription fee for using the campus swimming pool and indoor squash court?",
    ),
    (
        "Q4",
        "What minimum percentage of batch-student support is required to propose a new student club, and which authority reviews the proposal first?",
    ),
    (
        "Q5",
        "What is the default WPA2 password for the Mirai_Student_5G campus Wi-Fi network?",
    ),
]


def main():
    parser = argparse.ArgumentParser(description="University Academic & Hostel Policy Advisor RAG")
    parser.add_argument("--question", "-q", type=str, help="Ask a single custom question")
    parser.add_argument("--json", action="store_true", help="Output raw JSON")
    args = parser.parse_args()

    if args.question:
        result = answer(args.question)
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(f"Question: {args.question}")
            print(f"Answer:   {result['answer']}")
            print(f"Sources:  {', '.join(result['sources']) if result['sources'] else 'None'}")
        return

    print("=== Project 1: University Academic & Hostel Policy Advisor ===\n")
    for label, q in ASSESSMENT_QUESTIONS:
        result = answer(q)
        print(f"{label}: {q}")
        print(f"Answer:  {result['answer']}")
        print(f"Sources: {', '.join(result['sources']) if result['sources'] else 'None'}")
        print("-" * 70)


if __name__ == "__main__":
    main()
