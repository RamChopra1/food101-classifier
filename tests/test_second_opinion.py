"""The outside-AI second opinion, with a fake server: no key, no cost, no network."""

import base64
import io
import json

import httpx
import numpy as np
import pytest
from google import genai
from PIL import Image

from food101.second_opinion import MAX_SIDE, SecondOpinion, SecondOpinionError, encode

PHOTO = np.full((1200, 900, 3), 120, dtype=np.uint8)
ANSWER = {
    "is_food": True,
    "dish": "Penne in creamy tomato sauce",
    "confidence": "high",
    "reason": "Short tube pasta in an orange sauce.",
}


def make(status=200, text=None, daily_limit=5):
    """A SecondOpinion whose real client talks to a fake server, plus the requests it got."""
    sent = []

    def reply(request):
        sent.append(json.loads(request.content))
        if status != 200:
            return httpx.Response(status, json={"error": {"message": "secret detail"}})
        answer = json.dumps(ANSWER) if text is None else text
        step = {"type": "model_output", "content": [{"type": "text", "text": answer}]}
        return httpx.Response(
            200,
            json={
                "id": "i1",
                "object": "interaction",
                "status": "completed",
                "model": "gemini-3.5-flash-lite",
                "created": "2026-12-14T00:00:00Z",
                "updated": "2026-12-14T00:00:00Z",
                "steps": [step] if answer else [],
            },
        )

    client = genai.Client(
        api_key="test",
        http_options={
            "httpx_client": httpx.Client(transport=httpx.MockTransport(reply)),
            "retry_options": {"attempts": 1},
        },
    )
    return SecondOpinion(client, daily_limit=daily_limit), sent


def test_names_a_dish_outside_the_101():
    opinion, sent = make()
    assert opinion.ask(PHOTO).dish == "Penne in creamy tomato sauce"
    text, image = sent[0]["input"][0]["content"]
    assert text["type"] == "text" and image["type"] == "image"
    assert "dish" in sent[0]["response_format"]["schema"]["properties"]
    assert sent[0]["store"] is False


def test_photo_is_shrunk_before_sending():
    sent = Image.open(io.BytesIO(base64.b64decode(encode(PHOTO))))
    assert max(sent.size) == MAX_SIDE


@pytest.mark.parametrize("status", [400, 429, 500])
def test_errors_are_friendly_and_hide_details(status):
    opinion, _ = make(status=status)
    with pytest.raises(SecondOpinionError) as error:
        opinion.ask(PHOTO)
    assert "secret detail" not in str(error.value)


@pytest.mark.parametrize("text", ["", '{"is_food": tr'])
def test_no_usable_answer(text):
    opinion, _ = make(text=text)
    with pytest.raises(SecondOpinionError):
        opinion.ask(PHOTO)


def test_daily_limit_stops_requests():
    opinion, sent = make(daily_limit=1)
    opinion.ask(PHOTO)
    with pytest.raises(SecondOpinionError, match="tomorrow"):
        opinion.ask(PHOTO)
    assert len(sent) == 1


def test_api_route_is_off_without_a_key(monkeypatch):
    from fastapi.testclient import TestClient

    from app.main import app

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    files = {"file": ("a.jpg", b"x", "image/jpeg")}
    assert TestClient(app).post("/second-opinion", files=files).status_code == 503
