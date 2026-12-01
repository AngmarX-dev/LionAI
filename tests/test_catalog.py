from lionai.catalog import format_examples, load_examples, retrieve_examples


def test_catalog_contains_diverse_examples():
    examples = load_examples()
    assert len(examples) >= 6
    assert {"rust-cli", "react-web", "android-kotlin"} <= {item["id"] for item in examples}


def test_retrieval_prefers_matching_technology():
    results = retrieve_examples("Build a React TypeScript frontend dashboard")
    assert results
    assert results[0]["id"] == "react-web"


def test_retrieval_is_bounded_and_deterministic():
    first = retrieve_examples("Rust CLI", 2)
    second = retrieve_examples("Rust CLI", 2)
    assert [item["id"] for item in first] == [item["id"] for item in second]
    assert len(first) <= 2


def test_format_examples_uses_project_plan_shape():
    rendered = format_examples(retrieve_examples("FastAPI backend"))
    assert '"project_name"' in rendered
    assert '"kind":"file"' in rendered


def test_catalog_marks_known_empty_roots_as_directories():
    by_id = {item["id"]: item for item in load_examples()}
    for example_id, path in [
        ("nextjs", "public"),
        ("laravel", "database/migrations"),
        ("swift-ios", "Daymark/Resources/Assets.xcassets"),
        ("unity-game", "Assets/Prefabs"),
        ("terraform-devops", "terraform"),
        ("terraform-devops", "kubernetes"),
        ("docs-site", "docs/guides"),
    ]:
        entries = dict((item_path, kind) for item_path, kind in by_id[example_id]["files"])
        assert entries[path] == "directory"
