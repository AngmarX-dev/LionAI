import pytest

import importlib.util
from pathlib import Path


_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compare_tokenizer_ids.py"
_SPEC = importlib.util.spec_from_file_location("compare_tokenizer_ids", _SCRIPT)
_MODULE = importlib.util.module_from_spec(_SPEC)
assert _SPEC is not None and _SPEC.loader is not None
_SPEC.loader.exec_module(_MODULE)
first_difference = _MODULE.first_difference
parse_token_ids = _MODULE.parse_token_ids


def test_parse_llama_cpp_token_ids():
    assert parse_token_ids("loading model...\n[1, 23, 456]\n") == [1, 23, 456]


def test_parse_token_ids_rejects_missing_list():
    with pytest.raises(ValueError, match="could not find"):
        parse_token_ids("model loaded but no tokens were printed")


def test_first_difference_reports_first_mismatched_id():
    assert first_difference([1, 2, 3], [1, 9, 3]) == {
        "index": 1,
        "sentencepiece_id": 2,
        "llama_cpp_id": 9,
    }


def test_first_difference_reports_length_mismatch():
    assert first_difference([1, 2, 3], [1, 2]) == {
        "index": 2,
        "sentencepiece_id": 3,
        "llama_cpp_id": None,
        "reason": "token_count_mismatch",
    }


def test_first_difference_returns_none_for_exact_match():
    assert first_difference([1, 2, 3], [1, 2, 3]) is None
