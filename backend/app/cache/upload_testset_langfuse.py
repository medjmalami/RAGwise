#!/usr/bin/env python3
"""Upload the semantic cache JSONL test set to Langfuse."""

import argparse
import json
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from langfuse import Langfuse


DEFAULT_TESTSET_PATH = Path(__file__).resolve().parents[2] / "ragwise_cache_testset.jsonl"


def load_cases(path):
    cases = []
    case_ids = set()
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                case = json.loads(line)
                if not isinstance(case, dict):
                    raise ValueError("expected a JSON object")
                for field in ("id", "seed_query", "probe_query", "expected"):
                    if not isinstance(case.get(field), str) or not case[field].strip():
                        raise ValueError(f"{field!r} must be a non-empty string")
                if case.get("condition") is not None and not isinstance(
                    case["condition"], dict
                ):
                    raise ValueError("'condition' must be an object or null")
                if case["id"] in case_ids:
                    raise ValueError(f"duplicate case ID {case['id']!r}")
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            case_ids.add(case["id"])
            cases.append(case)

    if not cases:
        raise ValueError(f"{path}: no cache test cases found")
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "jsonl_path",
        type=Path,
        nargs="?",
        default=DEFAULT_TESTSET_PATH,
        help="Path to the semantic cache test set JSONL",
    )
    parser.add_argument("--dataset-name", default="ragwise_cache_testset")
    parser.add_argument(
        "--description",
        default="RAGwise semantic cache behavior test cases",
    )
    args = parser.parse_args()

    try:
        cases = load_cases(args.jsonl_path)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Loaded {len(cases)} cases from {args.jsonl_path}")

    from app.config.config import settings

    client = Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        host=settings.langfuse_base_url,
    )

    try:
        if not client.auth_check():
            parser.exit(1, "Langfuse authentication failed.\n")

        dataset = client.create_dataset(
            name=args.dataset_name,
            description=args.description,
            metadata={"source": "semantic_cache", "n_rows": len(cases)},
        )
        print(f"Created (or reused) dataset '{args.dataset_name}'")

        for index, case in enumerate(cases, start=1):
            # Scope the stable item ID to the dataset so reruns upsert items.
            item_id = str(uuid5(NAMESPACE_URL, f"langfuse:{dataset.id}:{case['id']}"))
            client.create_dataset_item(
                dataset_name=args.dataset_name,
                id=item_id,
                input={
                    "seed_query": case["seed_query"],
                    "probe_query": case["probe_query"],
                    "condition": case.get("condition"),
                },
                expected_output=case["expected"],
                metadata={
                    key: value
                    for key, value in case.items()
                    if key not in ("seed_query", "probe_query", "condition", "expected")
                },
            )
            if index % 20 == 0:
                print(f"  uploaded {index}/{len(cases)} items...")
    finally:
        client.flush()

    print(f"Done — {len(cases)} items uploaded to dataset '{args.dataset_name}'.")


if __name__ == "__main__":
    main()
