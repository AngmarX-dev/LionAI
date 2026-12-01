import pytest
from pydantic import ValidationError

from lionai.schema import ProjectPlan


def test_normalizes_project_name_and_deduplicates_case_insensitively():
    plan = ProjectPlan(
        project_name=" My New App! ",
        files=[{"path": "src/main.py"}, {"path": "SRC/Main.py"}],
    )
    normalized = plan.normalized(10)
    assert normalized.project_name == "My-New-App"
    assert len(normalized.files) == 1


@pytest.mark.parametrize(
    "path",
    ["../escape", "/absolute", "C:/outside", "src/../x", "src//x", "bad?.txt", "NUL.txt", "trailing."],
)
def test_rejects_unsafe_or_nonportable_paths(path):
    with pytest.raises(ValidationError):
        ProjectPlan(project_name="safe", files=[{"path": path}])


def test_rejects_invalid_entry_kind():
    with pytest.raises(ValidationError):
        ProjectPlan(project_name="safe", files=[{"path": "src", "kind": "symlink"}])


def test_rejects_file_as_parent():
    with pytest.raises(ValidationError):
        ProjectPlan(
            project_name="safe",
            files=[{"path": "src", "kind": "file"}, {"path": "src/main.py"}],
        )


def test_rejects_case_insensitive_file_directory_conflict():
    with pytest.raises(ValidationError):
        ProjectPlan(
            project_name="safe",
            files=[{"path": "Assets", "kind": "directory"}, {"path": "assets", "kind": "file"}],
        )
