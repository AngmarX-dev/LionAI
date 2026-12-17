from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path


def post_chat(base_url: str, model: str, messages: list[dict], timeout: int, max_tokens: int, seed: int) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.2,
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
        return json.loads(response.read().decode("utf-8"))


def wait_for_server(base_url: str, timeout_seconds: int) -> None:
    deadline = time.monotonic() + timeout_seconds
    last_error = None
    while time.monotonic() < deadline:
        try:
            request = urllib.request.Request(base_url.rstrip("/") + "/models")
            with urllib.request.urlopen(request, timeout=5) as response:
                if response.status == 200:
                    return
        except Exception as exc:  # server startup can take several minutes while loading a 5 GB model
            last_error = str(exc)
        time.sleep(5)
    raise RuntimeError(f"llama-server did not become ready: {last_error}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run independent Qwen3-8B GGUF inference on the fixed 100-example review set.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="Qwen3-8B-Q4_K_M")
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--startup-timeout", type=int, default=600)
    parser.add_argument("--max-tokens", type=int, default=220)
    args = parser.parse_args()

    if not args.input.is_file():
        raise SystemExit(f"Input dataset not found: {args.input}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    with args.input.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                row = json.loads(line)
                if len(row.get("messages", [])) < 3:
                    raise ValueError(f"Malformed sample at line {line_number}")
                rows.append(row)

    if len(rows) != 100:
        raise SystemExit(f"Expected exactly 100 fixed review samples, found {len(rows)}")

    wait_for_server(args.base_url, args.startup_timeout)

    results_path = args.output_dir / "qwen3_8b_results.jsonl"
    latencies = []
    prompt_tokens = []
    completion_tokens = []
    failures = []
    outputs = []

    with results_path.open("w", encoding="utf-8", newline="\n") as output_stream:
        for index, row in enumerate(rows, 1):
            original_system = row["messages"][0]["content"].strip()
            user_content = row["messages"][1]["content"]
            # Each example is a new, stateless chat-completions request. No prior messages are sent.
            messages = [
                {"role": "system", "content": original_system + "\n/no_think"},
                {"role": "user", "content": user_content},
            ]
            started = time.monotonic()
            result_row = {
                "id": row.get("id"),
                "family_id": row.get("family_id"),
                "split": row.get("split"),
                "model": args.model,
                "context_policy": "one independent stateless request per repository",
                "reference_target": row["messages"][2]["content"],
            }
            try:
                response = post_chat(
                    args.base_url, args.model, messages, args.timeout, args.max_tokens, 42 + index
                )
                choice = response.get("choices", [{}])[0]
                generated = choice.get("message", {}).get("content", "")
                usage = response.get("usage", {})
                elapsed = time.monotonic() - started
                result_row.update({
                    "output": generated.strip(),
                    "finish_reason": choice.get("finish_reason"),
                    "latency_seconds": round(elapsed, 3),
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "status": "ok" if generated.strip() else "empty",
                })
                latencies.append(elapsed)
                if isinstance(usage.get("prompt_tokens"), int):
                    prompt_tokens.append(usage["prompt_tokens"])
                if isinstance(usage.get("completion_tokens"), int):
                    completion_tokens.append(usage["completion_tokens"])
                outputs.append(generated.strip())
                if not generated.strip():
                    failures.append({"id": row.get("id"), "error": "empty model response"})
            except (urllib.error.URLError, TimeoutError, ValueError, KeyError, IndexError) as exc:
                elapsed = time.monotonic() - started
                result_row.update({
                    "output": "",
                    "latency_seconds": round(elapsed, 3),
                    "status": "error",
                    "error": str(exc),
                })
                failures.append({"id": row.get("id"), "error": str(exc)})
            output_stream.write(json.dumps(result_row, ensure_ascii=False) + "\n")
            output_stream.flush()
            print(f"[{index:03d}/100] {result_row['status']} {result_row['id']} ({result_row['latency_seconds']}s)", flush=True)

    nonempty = [value for value in outputs if value]
    normalized = [value.casefold().strip() for value in nonempty]
    report = {
        "task": "project_structure_to_reconstructed_user_request",
        "model": "Qwen3-8B-Instruct",
        "model_repository": "Qwen/Qwen3-8B-GGUF",
        "quantization": "Q4_K_M",
        "format": "GGUF",
        "runtime": "llama.cpp",
        "execution": "CPU-only",
        "dataset": str(args.input),
        "expected_examples": 100,
        "processed_examples": len(rows),
        "successful_nonempty_outputs": len(nonempty),
        "failed_or_empty_outputs": len(failures),
        "unique_outputs": len(set(normalized)),
        "duplicate_output_count": len(normalized) - len(set(normalized)),
        "average_latency_seconds": round(statistics.mean(latencies), 3) if latencies else None,
        "median_latency_seconds": round(statistics.median(latencies), 3) if latencies else None,
        "total_inference_seconds": round(sum(latencies), 3),
        "average_prompt_tokens": round(statistics.mean(prompt_tokens), 2) if prompt_tokens else None,
        "average_completion_tokens": round(statistics.mean(completion_tokens), 2) if completion_tokens else None,
        "max_tokens": args.max_tokens,
        "context_policy": "each sample sent as a separate stateless request; no conversation history reused",
        "supervision_note": "The reference targets are synthetic reconstructions, not original repository requirements.",
        "failures": failures,
        "results_file": results_path.name,
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
