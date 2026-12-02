"""Runtime-output classification shared by evaluators and tests."""
from __future__ import annotations

import json
from typing import Any

from lionai.structure_validation import extract_json_object, validate_project_tree


def parse_and_validate(text: str) -> tuple[dict[str, Any] | None, str, str | None]:
    """Classify generation failures without conflating truncation and bad schemas."""
    try:
        payload = extract_json_object(text)
    except json.JSONDecodeError as exc:
        return None, "malformed_json", str(exc)
    except ValueError as exc:
        message = str(exc)
        if "incomplete JSON object" in message:
            return None, "incomplete_json", message
        return None, "no_json", message

    try:
        validate_project_tree(payload)
    except ValueError as exc:
        return payload, "schema_invalid", str(exc)
    return payload, "valid", None
