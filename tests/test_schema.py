import pytest
from pydantic import ValidationError
from lionai.schema import ProjectPlan

def test_normalizes_project_name_and_deduplicates():
    plan = ProjectPlan(project_name=" My New App! ", files=[{"path":"src/main.py"},{"path":"src/main.py"}])
    normalized = plan.normalized(10)
    assert normalized.project_name == "My-New-App"
    assert len(normalized.files) == 1

@pytest.mark.parametrize("path", ["../escape", "/absolute", "C:/outside", "src/../x", "src//x"])
def test_rejects_unsafe_paths(path):
    with pytest.raises(ValidationError):
        ProjectPlan(project_name="safe", files=[{"path": path}])
