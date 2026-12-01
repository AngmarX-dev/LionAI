from pathlib import Path

import pytest

from lionai.schema import ProjectPlan
from lionai.scaffold import ScaffoldError, create_project


def test_creates_empty_files_and_explicit_directories(tmp_path: Path):
    plan = ProjectPlan(
        project_name="sample-app",
        files=[
            {"path": "src", "kind": "directory"},
            {"path": "src/main.py"},
            {"path": "tests", "kind": "directory"},
        ],
    )
    root = create_project(plan, tmp_path)
    assert (root / "src").is_dir()
    assert (root / "src/main.py").is_file()
    assert (root / "src/main.py").read_text() == ""
    assert (root / "tests").is_dir()


def test_refuses_existing_target_without_merge_flag(tmp_path: Path):
    plan = ProjectPlan(project_name="sample", files=[{"path": "README.md"}])
    create_project(plan, tmp_path)
    with pytest.raises(ScaffoldError):
        create_project(plan, tmp_path)


def test_merge_preserves_existing_file_contents(tmp_path: Path):
    plan = ProjectPlan(project_name="sample", files=[{"path": "README.md"}, {"path": "src/app.py"}])
    root = create_project(plan, tmp_path)
    (root / "README.md").write_text("keep me", encoding="utf-8")
    create_project(plan, tmp_path, overwrite=True)
    assert (root / "README.md").read_text(encoding="utf-8") == "keep me"
    assert (root / "src/app.py").read_text(encoding="utf-8") == ""


def test_preflight_prevents_partial_write_on_type_conflict(tmp_path: Path):
    plan = ProjectPlan(project_name="sample", files=[{"path": "new/file.txt"}, {"path": "blocked"}])
    root = tmp_path / "sample"
    root.mkdir()
    (root / "blocked").mkdir()
    with pytest.raises(ScaffoldError):
        create_project(plan, tmp_path, overwrite=True)
    assert not (root / "new").exists()
