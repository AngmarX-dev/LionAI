from pathlib import Path
import pytest
from lionai.schema import ProjectPlan
from lionai.scaffold import create_project, ScaffoldError

def test_creates_empty_project_files(tmp_path: Path):
    plan = ProjectPlan(project_name="sample-app", files=[{"path":"src/main.py"},{"path":"tests"}])
    root = create_project(plan, tmp_path)
    assert (root / "src/main.py").is_file()
    assert (root / "src/main.py").read_text() == ""
    assert (root / "tests").is_file()

def test_refuses_existing_target(tmp_path: Path):
    plan = ProjectPlan(project_name="sample", files=[{"path":"README.md"}])
    create_project(plan, tmp_path)
    with pytest.raises(ScaffoldError):
        create_project(plan, tmp_path)
