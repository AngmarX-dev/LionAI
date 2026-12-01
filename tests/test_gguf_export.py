import pytest


def test_export_requires_optional_dependencies(tmp_path):
    from lionai.gguf_export import export_checkpoint

    # Missing paths are rejected before optional imports are needed.
    with pytest.raises(FileNotFoundError):
        export_checkpoint(tmp_path / "missing.pt", tmp_path / "missing.model", tmp_path / "out.gguf")
