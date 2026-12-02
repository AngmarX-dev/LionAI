import pytest

from lionai.structure_validation import extract_json_object, validate_project_tree


def test_extract_json_object_ignores_surrounding_text_and_braces_in_strings():
    result = extract_json_object('prefix {"project_name":"a}b","summary":"ok","files":[{"path":"README.md","kind":"file"}]} suffix')
    assert result["project_name"] == "a}b"


def test_validate_accepts_nested_tree_with_explicit_parents():
    payload = {
        "project_name": "photo-vault",
        "summary": "A photo library project.",
        "files": [
            {"path": "src", "kind": "directory"},
            {"path": "src/catalog", "kind": "directory"},
            {"path": "src/catalog/index.py", "kind": "file"},
            {"path": "README.md", "kind": "file"},
        ],
    }
    assert validate_project_tree(payload) == payload


@pytest.mark.parametrize("entries, message", [
    ([{"path": "../escape", "kind": "file"}], "unsafe"),
    ([{"path": "src/main.py", "kind": "file"}], "missing parent"),
    ([{"path": "src", "kind": "file"}, {"path": "src/main.py", "kind": "file"}], "file used as parent"),
    ([{"path": "Readme.md", "kind": "file"}, {"path": "README.md", "kind": "file"}], "case-colliding"),
    ([{"path": "src", "kind": "directory"}, {"path": "src/main.py", "kind": "file", "content": "x"}], "exactly path and kind"),
])
def test_validate_rejects_invalid_trees(entries, message):
    payload = {"project_name": "demo", "summary": "Demo", "files": entries}
    with pytest.raises(ValueError, match=message):
        validate_project_tree(payload)


def test_extract_rejects_truncated_json():
    with pytest.raises(ValueError, match="incomplete"):
        extract_json_object('{"project_name":"demo"')
