"""Delete one Langfuse experiment by its exact run name."""

import argparse
from collections.abc import Iterator
from datetime import datetime, timezone
from urllib.parse import quote

import httpx


def iter_records(client: httpx.Client, endpoint: str, **params: str) -> Iterator[dict]:
    seen_cursors = set()
    while True:
        response = client.get(endpoint, params=params)
        response.raise_for_status()
        page = response.json()
        if isinstance(page, list):
            yield from page
            return

        yield from page["data"]
        meta = page.get("meta") or {}
        cursor = meta.get("cursor") or meta.get("nextCursor")
        if not cursor:
            return
        if cursor in seen_cursors:
            raise SystemExit(f"Langfuse returned a repeated cursor for {endpoint}.")
        seen_cursors.add(cursor)
        params["cursor"] = cursor


def cleanup_run(client: httpx.Client, dataset_name: str, run_name: str) -> None:
    dataset_path = f"datasets/{quote(dataset_name, safe='')}"
    response = client.get(f"v2/{dataset_path}")
    if response.status_code in (404, 405):
        response = client.get(dataset_path)
    response.raise_for_status()
    dataset = response.json()
    created_at = dataset.get("createdAt") or dataset.get("created_at")
    from_start = "2000-01-01T00:00:00.000Z"
    if created_at:
        created = datetime.fromisoformat(created_at)
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        from_start = created.astimezone(timezone.utc).isoformat(timespec="milliseconds")
        from_start = from_start.replace("+00:00", "Z")

    matches = [
        experiment
        for experiment in iter_records(
            client,
            "experiments",
            fromStartTime=from_start,
            datasetId=dataset["id"],
            name=run_name,
        )
        if experiment.get("name") == run_name
    ]
    if not matches:
        raise SystemExit(f"No experiment named {run_name!r} in dataset {dataset_name!r}.")
    if len(matches) > 1:
        raise SystemExit(f"Multiple experiments named {run_name!r} in {dataset_name!r}.")
    experiment_id = matches[0].get("id")
    if not experiment_id:
        raise SystemExit(f"Experiment {run_name!r} has no ID.")

    trace_ids = set()
    for item in iter_records(
        client, "experiment-items", fromStartTime=from_start, experimentId=experiment_id
    ):
        trace_id = item.get("traceId") or item.get("trace_id")
        if not trace_id:
            raise SystemExit(f"An item in experiment {run_name!r} has no trace ID.")
        trace_ids.add(trace_id)
    if not trace_ids:
        raise SystemExit(f"No traces found for experiment {run_name!r}.")

    print(f"Experiment {run_name!r} ({experiment_id}) in dataset {dataset_name!r}.")
    print(f"This deletes {len(trace_ids)} traces and their observations and scores.")
    if input("Proceed? (y/N) ").strip().lower() != "y":
        print("Aborted.")
        return

    ordered_ids = sorted(trace_ids)
    for offset in range(0, len(ordered_ids), 100):
        try:
            response = client.request(
                "DELETE", "traces", json={"traceIds": ordered_ids[offset : offset + 100]}
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise SystemExit(
                f"Langfuse accepted deletion of {offset}/{len(ordered_ids)} traces "
                f"before the request failed. {exc}"
            ) from exc
    print(f"Langfuse accepted deletion of {len(ordered_ids)} traces for {run_name!r}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_name", help="Exact experiment run name in Langfuse")
    parser.add_argument("--dataset", default="ragwise_ragas_testset", help="Dataset name")
    args = parser.parse_args()

    from app.config.config import settings

    with httpx.Client(
        base_url=f"{settings.langfuse_base_url.rstrip('/')}/api/public/",
        auth=(settings.langfuse_public_key, settings.langfuse_secret_key),
        timeout=30,
    ) as client:
        try:
            cleanup_run(client, args.dataset, args.run_name)
        except httpx.HTTPError as exc:
            raise SystemExit(f"Langfuse request failed. {exc}") from exc


if __name__ == "__main__":
    main()
