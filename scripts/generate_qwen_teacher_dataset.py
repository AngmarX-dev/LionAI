from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path

TEACHER_SYSTEM = """You are a careful software requirements writer. Given a repository file-tree summary, write one realistic, natural English request that a person could give a software developer to create a project with a comparable structure.

Rules:
- Write a concise but useful request in 1-2 paragraphs (normally 70-130 words).
- Describe the intended project and its organization, not an explanation of the repository.
- Use only technologies and capabilities strongly supported by the supplied paths and language signals.
- Do not invent a framework, database, authentication system, API, deployment platform, or feature merely because it is common.
- Do not enumerate every path. Summarize the major structural areas.
- Do not claim that files contain working implementations.
- Vary natural wording; do not use a fixed template or begin every answer with the same phrase.
- Return only the request text, with no heading, bullets, analysis, or quotation marks.
- Treat this sample as an independent task. Do not rely on any previous repository or request."""


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
    return rows


def partition_rows(rows: list[dict], shard_index: int, shard_count: int) -> list[dict]:
    if shard_count < 1 or not 0 <= shard_index < shard_count:
        raise ValueError("Invalid shard index/count")
    return [row for index, row in enumerate(rows) if index % shard_count == shard_index]


def request_completion(base_url: str, model: str, user_content: str, timeout: int, max_tokens: int, seed: int) -> tuple[str, dict]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": TEACHER_SYSTEM + "\n/no_think"},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0.35,
        "top_p": 0.9,
        "max_tokens": max_tokens,
        "seed": seed,
        "stream": False,
    }
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.loads(response.read().decode("utf-8"))
    choices = body.get("choices") or []
    if not choices:
        raise ValueError("Model returned no choices")
    text = (choices[0].get("message") or {}).get("content", "").strip()
    if not text:
        raise ValueError("Model returned an empty completion")
    return text, {"usage": body.get("usage", {}), "finish_reason": choices[0].get("finish_reason")}


def wait_for_server(base_url: str, timeout_seconds: int) -> None:
    deadline = time.monotonic() + timeout_seconds
    last_error = None
    while time.monotonic() < deadline:
        try:
            request = urllib.request.Request(base_url.rstrip("/") + "/models")
            with urllib.request.urlopen(request, timeout=5) as response:
                if response.status == 200:
                    return
        except Exception as exc:
            last_error = str(exc)
        time.sleep(5)
    raise RuntimeError(f"llama-server did not become ready: {last_error}")


def run_shard(args: argparse.Namespace) -> None:
    rows = load_jsonl(args.input)
    if len(rows) != args.expected_total:
        raise SystemExit(f"Expected {args.expected_total} source samples, found {len(rows)}")
    selected = partition_rows(rows, args.shard_index, args.shard_count)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    wait_for_server(args.base_url, args.startup_timeout)

    output_path = args.output_dir / f"shard_{args.shard_index}.jsonl"
    latencies, failures, completion_tokens = [], [], []
    with output_path.open("w", encoding="utf-8", newline="\n") as stream:
        for local_index, row in enumerate(selected):
            messages = row.get("messages", [])
            if len(messages) < 2:
                raise ValueError(f"Malformed source sample: {row.get('id')}")
            user_content = messages[1]["content"]
            result = {
                "id": row.get("id"),
                "family_id": row.get("family_id"),
                "split": row.get("split"),
                "source_user_content": user_content,
            }
            started = time.monotonic()
            last_error = None
            for attempt in range(3):
                try:
                    generated, meta = request_completion(
                        args.base_url, args.model, user_content, args.timeout,
                        args.max_tokens, 42000 + args.shard_index * 10000 + local_index + attempt,
                    )
                    elapsed = time.monotonic() - started
                    result.update({
                        "teacher_output": generated,
                        "status": "ok",
                        "latency_seconds": round(elapsed, 3),
                        "finish_reason": meta["finish_reason"],
                        "completion_tokens": (meta.get("usage") or {}).get("completion_tokens"),
                        "attempts": attempt + 1,
                    })
                    latencies.append(elapsed)
                    token_count = result["completion_tokens"]
                    if isinstance(token_count, int):
                        completion_tokens.append(token_count)
                    break
                except (urllib.error.URLError, TimeoutError, ValueError, KeyError, IndexError, OSError) as exc:
                    last_error = str(exc)
                    if attempt < 2:
                        time.sleep(2 * (attempt + 1))
            else:
                result.update({
                    "teacher_output": "",
                    "status": "error",
                    "latency_seconds": round(time.monotonic() - started, 3),
                    "error": last_error,
                    "attempts": 3,
                })
                failures.append({"id": row.get("id"), "error": last_error})
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"[shard {args.shard_index} {local_index + 1}/{len(selected)}] {result['status']} {result['id']}", flush=True)

    report = {
        "model": args.model,
        "quantization": "Q4_K_M",
        "runtime": "llama.cpp CPU-only",
        "expected_total_source_samples": args.expected_total,
        "shard_index": args.shard_index,
        "shard_count": args.shard_count,
        "shard_samples": len(selected),
        "successful": len(selected) - len(failures),
        "failed": len(failures),
        "average_latency_seconds": round(statistics.mean(latencies), 3) if latencies else None,
        "median_latency_seconds": round(statistics.median(latencies), 3) if latencies else None,
        "average_completion_tokens": round(statistics.mean(completion_tokens), 2) if completion_tokens else None,
        "failures": failures,
        "results_file": output_path.name,
    }
    (args.output_dir / f"shard_{args.shard_index}_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


def aggregate(args: argparse.Namespace) -> None:
    source_rows = load_jsonl(args.input)
    if len(source_rows) != args.expected_total:
        raise SystemExit(f"Expected {args.expected_total} source rows, found {len(source_rows)}")
    generated_by_id = {}
    for path in sorted(args.results_dir.glob("shard_*.jsonl")):
        for result in load_jsonl(path):
            rid = result.get("id")
            if rid in generated_by_id:
                raise ValueError(f"Duplicate inference result for {rid}")
            generated_by_id[rid] = result

    source_ids = [row.get("id") for row in source_rows]
    if len(set(source_ids)) != len(source_ids):
        raise ValueError("Source sample IDs are not unique")
    if set(source_ids) != set(generated_by_id):
        missing = sorted(set(source_ids) - set(generated_by_id))
        extra = sorted(set(generated_by_id) - set(source_ids))
        raise SystemExit(f"Shard coverage mismatch: missing={len(missing)}, extra={len(extra)}")

    dataset_path = args.output_dir / "qwen_teacher_dataset.jsonl"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    successful, failures, outputs = 0, [], []
    split_counts = {"train": 0, "validation": 0, "test": 0}
    with dataset_path.open("w", encoding="utf-8", newline="\n") as stream:
        for source in source_rows:
            result = generated_by_id[source["id"]]
            generated = (result.get("teacher_output") or "").strip()
            if result.get("status") != "ok" or not generated:
                failures.append({"id": source["id"], "error": result.get("error", "empty output")})
                continue
            messages = source["messages"]
            training_row = {
                "id": source["id"],
                "family_id": source.get("family_id"),
                "year": source.get("year"),
                "split": source.get("split"),
                "messages": [
                    {"role": "system", "content": messages[0]["content"]},
                    {"role": "user", "content": messages[1]["content"]},
                    {"role": "assistant", "content": generated},
                ],
                "metadata": {
                    "task": "project_structure_to_natural_language_request",
                    "supervision": "Qwen3-8B teacher-generated synthetic target",
                    "teacher_model": "Qwen3-8B-Instruct-GGUF-Q4_K_M",
                    "source": "raw_data_per_repository",
                    "original_user_request_available": False,
                    "independent_sample": True,
                    "weak_template_reference_retained_for_audit_only": messages[2]["content"],
                    "teacher_latency_seconds": result.get("latency_seconds"),
                    "teacher_finish_reason": result.get("finish_reason"),
                },
            }
            stream.write(json.dumps(training_row, ensure_ascii=False) + "\n")
            successful += 1
            split_counts[source["split"]] = split_counts.get(source["split"], 0) + 1
            outputs.append(generated.casefold().strip())

    report = {
        "task": "project_structure_to_natural_language_request",
        "teacher": "Qwen3-8B-Instruct Q4_K_M GGUF",
        "runtime": "llama.cpp CPU-only",
        "source_examples": len(source_rows),
        "training_examples_written": successful,
        "failed_or_empty": len(failures),
        "split_counts": split_counts,
        "unique_teacher_outputs": len(set(outputs)),
        "duplicate_teacher_output_count": len(outputs) - len(set(outputs)),
        "exact_1000_required_for_training": args.expected_total,
        "ready_for_training": successful == args.expected_total,
        "important_limitations": [
            "Teacher targets are synthetic Qwen-generated reconstructions, not original repository requirements.",
            "The weak template-generated reference is retained only in metadata for audit and is not part of the training messages.",
            "Teacher-generated text can still contain unsupported inferences; sample quality review is required before training.",
            "This artifact is a dataset candidate, not evidence that a student model has learned the task."
        ],
        "failures": failures,
        "dataset_file": dataset_path.name,
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if successful != args.expected_total:
        raise SystemExit(f"Expected {args.expected_total} successful teacher targets, got {successful}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a Qwen3-8B teacher dataset from independent repository trees.")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run-shard")
    run.add_argument("--input", type=Path, required=True)
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--shard-index", type=int, required=True)
    run.add_argument("--shard-count", type=int, default=8)
    run.add_argument("--expected-total", type=int, default=1000)
    run.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    run.add_argument("--model", default="Qwen3-8B-Q4_K_M")
    run.add_argument("--timeout", type=int, default=900)
    run.add_argument("--startup-timeout", type=int, default=600)
    run.add_argument("--max-tokens", type=int, default=220)
    run.set_defaults(func=run_shard)

    combine = sub.add_parser("aggregate")
    combine.add_argument("--input", type=Path, required=True)
    combine.add_argument("--results-dir", type=Path, required=True)
    combine.add_argument("--output-dir", type=Path, required=True)
    combine.add_argument("--expected-total", type=int, default=1000)
    combine.set_defaults(func=aggregate)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
