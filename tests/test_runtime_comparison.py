import importlib.util
from pathlib import Path


_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compare_checkpoint_gguf.py"
_SPEC = importlib.util.spec_from_file_location("compare_checkpoint_gguf", _SCRIPT)
_MODULE = importlib.util.module_from_spec(_SPEC)
assert _SPEC is not None and _SPEC.loader is not None
_SPEC.loader.exec_module(_MODULE)
parse_and_validate = _MODULE.parse_and_validate


def test_comparison_classifies_valid_json():
    payload, status, error = parse_and_validate(
        '{"project_name":"demo","summary":"Demo","files":[{"path":"README.md","kind":"file"}]}'
    )
    assert status == "valid"
    assert payload["project_name"] == "demo"
    assert error is None


def test_comparison_classifies_incomplete_json_separately():
    payload, status, error = parse_and_validate('{"project_name":"demo","files":[')
    assert payload is None
    assert status == "incomplete_json"
    assert error


def test_comparison_classifies_malformed_json_separately():
    payload, status, error = parse_and_validate(
        '{"project_name":"demo","summary":"Demo","files":[,]}'
    )
    assert payload is None
    assert status == "malformed_json"
    assert error


def test_comparison_classifies_schema_invalid_json():
    payload, status, error = parse_and_validate('{"project_name":"demo"}')
    assert payload == {"project_name": "demo"}
    assert status == "schema_invalid"
    assert error


def test_comparison_classifies_missing_json():
    payload, status, error = parse_and_validate("model output was plain text")
    assert payload is None
    assert status == "no_json"
    assert error
