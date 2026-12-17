import json

from lionai.data.benchmark_validation import validate_benchmark


def test_independent_benchmark_has_bilingual_pairs_and_no_seed_prompt_overlap(tmp_path):
    seeds = tmp_path / "seeds.jsonl"
    seeds.write_text(json.dumps({
        "id": "seed",
        "technology": "Flask",
        "fa": ["یک API بساز."],
        "en": ["Build an API."],
    }) + "\n", encoding="utf-8")
    rows = []
    for language, prompt in (("fa", "یک ابزار Zig برای پردازش فایل بساز."), ("en", "Build a Zig file processing tool.")):
        rows.append({
            "id": f"{language}_zig",
            "project_id": "zig_tool",
            "language": language,
            "technology": "Zig",
            "prompt": prompt,
            "required_path_groups": [["src/main.zig"], ["build.zig"]],
        })
    benchmark = tmp_path / "benchmark.jsonl"
    benchmark.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
                         encoding="utf-8")
    report = validate_benchmark(benchmark, seeds)
    assert report["valid"]
    assert report["benchmark_cases"] == 2
    assert report["independent_projects"] == 1


def test_benchmark_rejects_seed_prompt_and_existing_technology(tmp_path):
    seeds = tmp_path / "seeds.jsonl"
    seeds.write_text(json.dumps({
        "id": "seed",
        "technology": "Flask",
        "fa": ["یک API بساز."],
        "en": ["Build an API."],
    }) + "\n", encoding="utf-8")
    row = {
        "id": "fa_bad",
        "project_id": "bad",
        "language": "fa",
        "technology": "Flask",
        "prompt": "یک API بساز.",
        "required_path_groups": [["app"]],
    }
    benchmark = tmp_path / "benchmark.jsonl"
    benchmark.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    report = validate_benchmark(benchmark, seeds)
    assert not report["valid"]
    assert any("overlaps curated training seed" in error for error in report["errors"])
    assert any("technology already occurs" in error for error in report["errors"])
