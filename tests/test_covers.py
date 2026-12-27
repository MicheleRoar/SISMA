"""Covers: cached once found, never blocking when Spotify does not answer."""
import requests

from app.services import covers as mod
from app.services.covers import Covers

A, B, C = "a" * 22, "b" * 22, "c" * 22
IMG = "https://i.scdn.co/image/xyz"


class Reply:
    def __init__(self, status=200, data=None):
        self.status_code, self._data = status, data or {}

    def json(self):
        return self._data


def test_found_covers_are_saved_and_not_asked_again(tmp_path, monkeypatch):
    asked = []

    def get(url, params, timeout):
        asked.append(params["url"][-22:])
        return Reply(data={"thumbnail_url": IMG} if params["url"].endswith(A) else {})

    monkeypatch.setattr(mod.requests, "get", get)
    c = Covers(tmp_path / "covers.json")
    assert c.get([A, B, A, "../bad"]) == {A: IMG}
    assert c.get([A, B]) == {A: IMG} and sorted(asked) == [A, B]
    assert Covers(tmp_path / "covers.json").get([A]) == {A: IMG} and len(asked) == 2


def test_only_spotify_images(tmp_path, monkeypatch):
    for bad in ("https://evil.test/x.jpg", "http://i.scdn.co/x", "https://evilscdn.co/x", "javascript:alert(1)", 3):
        monkeypatch.setattr(mod.requests, "get", lambda *a, **k: Reply(data={"thumbnail_url": bad}))
        assert Covers(tmp_path / "covers.json").get([A]) == {}


def test_offline_or_refused_is_retried_later(tmp_path, monkeypatch):
    c = Covers(tmp_path / "covers.json")

    def offline(*a, **k):
        raise requests.ConnectionError()

    monkeypatch.setattr(mod.requests, "get", offline)
    assert c.get([A, B, C]) == {}
    monkeypatch.setattr(mod.requests, "get", lambda *a, **k: Reply(429))
    assert c.get([A]) == {}
    monkeypatch.setattr(mod.requests, "get", lambda *a, **k: Reply(data={"thumbnail_url": IMG}))
    assert c.get([A, B, C]) == {A: IMG, B: IMG, C: IMG}
