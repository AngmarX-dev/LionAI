import json

from scripts.audit_dataset import audit_dataset, jaccard, normalize_text


def test_normalization_handles_persian_joiners_and_case():
    assert normalize_text("LionAI\u200c CPU  TEST") == normalize_text("lionai cpu test")


def test_jaccard_is_stable():
    assert jaccard({"a", "b"}, {"b", "c"}) == 1 / 3
    assert jaccard(set(), set()) == 1.0


def test_audit_counts_valid_instruction_and_pretraining(tmp_path):
    instruction = tmp_path / "instruction_batch_001.jsonl"
    pretraining = tmp_path / "pretraining_batch_001.jsonl"
    instruction.write_text(json.dumps({
        "id": "i-1", "task": "project_structure_generation", "language": "fa",
        "domain": "generic", "input": "یک پروژه بساز",
        "expected_output": {"project_name": "sample", "directories": [], "files": []},
    }, ensure_ascii=False) + "\n", encoding="utf-8")
    pretraining.write_text(json.dumps({
        "id": "p-1", "domain": "architecture", "text": "A modular system has boundaries.",
        "source": "synthetic_authored_for_lionai",
    }) + "\n", encoding="utf-8")

    report = audit_dataset([instruction, pretraining])
    assert report["passed"] is True
    assert report["records_scanned"] == 2
    assert report["record_types"] == {"instruction": 1, "pretraining": 1}
    assert report["records_without_language_metadata"] == 1


def test_audit_reports_duplicate_ids_and_invalid_json(tmp_path):
    source = tmp_path / "pretraining_batch_001.jsonl"
    source.write_text(
        json.dumps({"id": "same", "domain": "x", "text": "one", "source": "synthetic"}) +
        "\n" +
        json.dumps({"id": "same", "domain": "x", "text": "two", "source": "synthetic"}) +
        "\n{broken\n",
        encoding="utf-8",
    )
    report = audit_dataset([source])
    assert report["passed"] is False
    assert any("duplicate id" in error["error"] for error in report["errors"])
    assert any("invalid JSON" in error["error"] for error in report["errors"])


def test_audit_detects_exact_and_near_duplicates(tmp_path):
    source = tmp_path / "pretraining_batch_001.jsonl"
    rows = [
        {"id": "a", "domain": "x", "language": "en", "text": "alpha beta gamma delta", "source": "synthetic"},
        {"id": "b", "domain": "x", "language": "en", "text": "alpha beta gamma delta", "source": "synthetic"},
        {"id": "c", "domain": "x", "language": "en", "text": "alpha beta gamma epsilon", "source": "synthetic"},
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    report = audit_dataset([source], near_duplicate_threshold=0.6)
    assert len(report["exact_duplicate_groups"]) == 1
    assert report["near_duplicate_candidates"]
