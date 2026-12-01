import httpx
import pytest
from lionai.llm import LocalModel, LocalModelError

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
    def __init__(self, **kwargs): pass
    def __enter__(self): return self
    def __exit__(self, *args): return False
    def post(self, url, headers, json):
        self.payloads.append(json)
        return self.responses.pop(0)

def test_retries_without_unsupported_response_format(monkeypatch):
    FakeClient.responses = [FakeResponse(400), FakeResponse(body={
        "choices": [{"message": {"content": '{"project_name":"demo"}'}}]})]
    FakeClient.payloads = []
    monkeypatch.setattr("lionai.llm.httpx.Client", FakeClient)
    assert LocalModel().complete_json("system", "user") == {"project_name": "demo"}
    assert "response_format" in FakeClient.payloads[0]
    assert "response_format" not in FakeClient.payloads[1]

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
