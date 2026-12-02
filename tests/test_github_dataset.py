import json

from lionai.github_dataset import _deduplicate_existing_records, collect_github_dataset


class FakeResponse:
    def __init__(self, payload):
        self.status_code = 200
        self.headers = {}
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class FakeClient:
    def __init__(self, repositories):
        self.repositories = repositories
        self.calls = []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append((url, params))
        if url.endswith("/search/repositories"):
            return FakeResponse({"items": self.repositories})
        name = url.split("/repos/", 1)[1].split("/git/trees/", 1)[0]
        if name == "owner/without-about":
            return FakeResponse({"tree": [{"path": "main.py", "type": "blob"}]})
        return FakeResponse({"tree": [
            {"path": "src", "type": "tree"},
            {"path": "src/main.py", "type": "blob"},
            {"path": "node_modules/pkg.js", "type": "blob"},
            {"path": ".env", "type": "blob"},
        ]})


def test_collector_requires_about_and_adds_create_a_prompt(tmp_path):
    repos = [
        {
            "full_name": "owner/no-description", "name": "no-description",
            "description": None, "license": {"spdx_id": "MIT"},
            "default_branch": "main", "stargazers_count": 10,
        },
        {
            "full_name": "owner/demo", "name": "demo",
            "description": "A modular Python API with tests",
            "license": {"spdx_id": "MIT"}, "default_branch": "main",
            "stargazers_count": 20, "html_url": "https://github.com/owner/demo",
        },
        {
            "full_name": "owner/unlicensed", "name": "unlicensed",
            "description": "A project without an approved license",
            "license": None, "default_branch": "main", "stargazers_count": 2,
        },
    ]
    output = tmp_path / "repositories.jsonl"
    report = collect_github_dataset(
        limit=10, output=output, token="test-token", client=FakeClient(repos)
    )
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert report["accepted"] == 1
    assert report["skipped_no_about"] == 1
    assert report["skipped_unapproved_or_missing_license"] == 1
    assert rows[0]["input"].startswith("Create a project scaffold for: A modular Python API with tests.")
    assert "return JSON with project_name" in rows[0]["input"]
    assert rows[0]["source_license"] == "MIT"
    assert rows[0]["expected_output"]["files"][1]["path"] == "src/main.py"
    assert not any(item["path"].startswith("node_modules") for item in rows[0]["expected_output"]["files"])
    assert report["source_file_contents_read"] is False


def test_collector_rejects_missing_token(tmp_path):
    import pytest
    from lionai.github_dataset import collect_github_dataset

    with pytest.raises(ValueError, match="GITHUB_TOKEN"):
        collect_github_dataset(limit=1, output=tmp_path / "data.jsonl", token="")



def test_collector_deduplicates_existing_jsonl_before_appending(tmp_path):
    output = tmp_path / "repositories.jsonl"
    first = {"id": "repo-existing", "input": "first copy"}
    duplicate = {"id": "repo-existing", "input": "duplicate copy"}
    another = {"id": "repo-other", "input": "keep"}
    output.write_text(
        "\\n".join(json.dumps(row) for row in (first, duplicate, another)) + "\\n",
        encoding="utf-8",
    )

    existing_ids = _deduplicate_existing_records(output)
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

    assert existing_ids == {"repo-existing", "repo-other"}
    assert rows == [first, another]


def test_collector_repository_id_uses_same_canonical_source_as_record(tmp_path):
    import hashlib

    repo = {
        "full_name": "Owner/UpperCaseRepo", "name": "UpperCaseRepo",
        "description": "A compact demo project",
        "license": {"spdx_id": "MIT"}, "default_branch": "Main",
        "stargazers_count": 1, "html_url": "https://github.com/Owner/UpperCaseRepo",
    }
    output = tmp_path / "repositories.jsonl"
    report = collect_github_dataset(
        limit=1, output=output, token="test-token", client=FakeClient([repo])
    )
    row = json.loads(output.read_text(encoding="utf-8").splitlines()[0])
    source = "Owner/UpperCaseRepo@Main"
    expected_id = "repo-" + hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]

    assert report["accepted"] == 1
    assert row["id"] == expected_id
