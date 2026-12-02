import httpx
import pytest

from lionai.llm import LocalModel, LocalModelError, project_json_schema


class FakeResponse:
    def __init__(self, status_code=200, body=None):
        self.status_code, self._body = status_code, body or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            request = httpx.Request("POST", "http://localhost/v1/chat/completions")
            response = httpx.Response(self.status_code, request=request)
            raise httpx.HTTPStatusError("request failed", request=request, response=response)

    def json(self):
        return self._body


class FakeClient:
    responses, payloads = [], []

    def __init__(self, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def post(self, url, headers, json):
        self.payloads.append(json)
        return self.responses.pop(0)


def _ok_response(content='{"project_name":"demo","summary":"Demo","files":[{"path":"README.md","kind":"file"}]}'):
    return FakeResponse(body={"choices": [{"message": {"content": content}}]})


def test_uses_strict_json_schema_for_constrained_generation(monkeypatch):
    FakeClient.responses = [_ok_response()]
    FakeClient.payloads = []
    monkeypatch.setattr("lionai.llm.httpx.Client", FakeClient)

    result = LocalModel().complete_json("system", "user")

    assert result["project_name"] == "demo"
    response_format = FakeClient.payloads[0]["response_format"]
    assert response_format["type"] == "json_schema"
    schema = response_format["json_schema"]["schema"]
    assert schema["additionalProperties"] is False
    assert schema["properties"]["files"]["items"]["additionalProperties"] is False
    assert schema["properties"]["files"]["items"]["properties"]["kind"]["enum"] == [
        "file", "directory"
    ]


def test_falls_back_to_json_mode_then_legacy_plain_response(monkeypatch):
    FakeClient.responses = [FakeResponse(400), _ok_response()]
    FakeClient.payloads = []
    monkeypatch.setattr("lionai.llm.httpx.Client", FakeClient)

    assert LocalModel().complete_json("system", "user")["project_name"] == "demo"
    assert FakeClient.payloads[0]["response_format"]["type"] == "json_schema"
    assert FakeClient.payloads[1]["response_format"] == {"type": "json_object"}


def test_falls_back_to_plain_json_for_very_old_servers(monkeypatch):
    FakeClient.responses = [FakeResponse(400), FakeResponse(400), _ok_response()]
    FakeClient.payloads = []
    monkeypatch.setattr("lionai.llm.httpx.Client", FakeClient)

    assert LocalModel().complete_json("system", "user")["project_name"] == "demo"
    assert "response_format" not in FakeClient.payloads[2]


def test_schema_limits_file_count():
    schema = project_json_schema(max_files=17)
    assert schema["properties"]["files"]["maxItems"] == 17


def test_accepts_text_content_parts(monkeypatch):
    FakeClient.responses = [FakeResponse(body={"choices": [{"message": {"content": [
        {"type": "text", "text": '{"ok":true}'}
    ]}}]})]
    monkeypatch.setattr("lionai.llm.httpx.Client", FakeClient)
    assert LocalModel().complete_json("system", "user") == {"ok": True}


def test_rejects_non_object_json(monkeypatch):
    FakeClient.responses = [FakeResponse(body={
        "choices": [{"message": {"content": '["not","an","object"]'}}]})]
    monkeypatch.setattr("lionai.llm.httpx.Client", FakeClient)
    with pytest.raises(LocalModelError):
        LocalModel().complete_json("system", "user")
