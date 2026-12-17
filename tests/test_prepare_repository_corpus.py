from scripts.prepare_repository_corpus import safe_path, split_for, read_repository

def test_safe_path():
    assert safe_path("../secret.txt") is None
    assert safe_path("/etc/passwd") is None
    assert safe_path(r"C:\Windows\system.ini") is None
    assert safe_path("app//models/./user.py") == "app/models/user.py"

def test_split_is_deterministic():
    assert split_for("owner_repo", 42) == split_for("owner_repo", 42)

def test_parent_directories_are_inferred(tmp_path):
    source = tmp_path / "sample.csv"
    source.write_text("app/routes/auth.py,f\nREADME.md,f\n", encoding="utf-8")
    entries, rejected, languages, paths = read_repository(source)
    assert entries["app"] == "d"
    assert entries["app/routes"] == "d"
    assert entries["app/routes/auth.py"] == "f"
    assert "python" in languages
    assert not rejected


def test_component_tokenizer_normalizes_high_cardinality_names():
    from scripts.prepare_repository_corpus import tokenize_component
    assert "<num>" in tokenize_component("user_123456")
    assert "<hex>" in tokenize_component("a1b2c3d4e5f67890")
    assert "auth" in tokenize_component("AuthService")
