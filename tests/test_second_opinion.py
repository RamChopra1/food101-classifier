"""The outside-AI second opinion, with a fake server: no key, no cost, no network."""

import base64
import io
import json

import anthropic
import httpx2
import numpy as np
import pytest
from PIL import Image

from food101.second_opinion import MAX_SIDE, SecondOpinion, SecondOpinionError, encode

PHOTO = np.full((1200, 900, 3), 120, dtype=np.uint8)
ANSWER = {
    "is_food": True,
    "dish": "Penne in creamy tomato sauce",
    "confidence": "high",
    "reason": "Short tube pasta in an orange sauce.",
}


def make(status=200, text=None, stop_reason="end_turn", daily_limit=5):
    """A SecondOpinion whose real client talks to a fake server, plus the requests it got."""
    sent = []

    def reply(request):
        sent.append(json.loads(request.content))
        if status != 200:
            error = {"type": "api_error", "message": "secret detail"}
            return httpx2.Response(status, json={"type": "error", "error": error})
        content = [{"type": "text", "text": json.dumps(ANSWER) if text is None else text}]
        return httpx2.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-5-5",
                "content": [] if stop_reason == "refusal" else content,
                "stop_reason": stop_reason,
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    client = anthropic.Anthropic(
        api_key="test",
        max_retries=0,
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(reply)),
    )
    return SecondOpinion(client, daily_limit=daily_limit), sent


def test_names_a_dish_outside_the_101():
    opinion, sent = make()
    assert opinion.ask(PHOTO).dish == "Penne in creamy tomato sauce"
    image, text = sent[0]["messages"][0]["content"]
    assert image["type"] == "image" and text["type"] == "text"
    assert sent[0]["output_config"]["effort"] == "low"
    assert sent[0]["output_config"]["format"]["type"] == "json_schema"


def test_photo_is_shrunk_before_sending():
    sent = Image.open(io.BytesIO(base64.b64decode(encode(PHOTO))))
    assert max(sent.size) == MAX_SIDE


@pytest.mark.parametrize("status", [401, 429, 500])
def test_errors_are_friendly_and_hide_details(status):
    opinion, _ = make(status=status)
    with pytest.raises(SecondOpinionError) as error:
        opinion.ask(PHOTO)
    assert "secret detail" not in str(error.value)


@pytest.mark.parametrize("bad", [{"stop_reason": "refusal"}, {"text": '{"is_food": tr'}])
def test_no_usable_answer(bad):
    opinion, _ = make(**bad)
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

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    files = {"file": ("a.jpg", b"x", "image/jpeg")}
    assert TestClient(app).post("/second-opinion", files=files).status_code == 503
