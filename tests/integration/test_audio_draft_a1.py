"""Audio-first preview must be bounded, local and not create a project."""

import base64
import io
import wave

import numpy as np
from fastapi.testclient import TestClient

from tab_refiner.api import create_app
from tab_refiner.gp import import_gp


def recording():
    rate = 44100
    samples = np.zeros(rate * 2, dtype=np.float32)
    for i, pitch in enumerate([64, 67, 69]):
        t = np.arange(round(rate * .35)) / rate
        start = round(rate * (.125 + .5 * i))
        samples[start:start + len(t)] = .5 * np.sin(2 * np.pi * 440 * 2 ** ((pitch - 69) / 12) * t)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes((samples * 32767).astype("<i2").tobytes())
    return buffer.getvalue()


def test_preview_and_explicit_import(tmp_path):
    app = create_app(tmp_path / "library")
    headers = {"Authorization": f"Bearer {app.state.token}"}
    with TestClient(app, base_url="http://127.0.0.1:8765", headers=headers) as client:
        before = client.get("/api/v1/projects").json()
        data = recording()
        response = client.post("/api/v1/audio-draft?bpm=120&tuning=standard", content=data,
                               headers={"Content-Type": "audio/wav"})
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["provisional"] is True
        assert report["recognizer"] == "short-window-yin-r1"
        assert report["gp_roundtrip_verified"] is True
        gp = base64.b64decode(report["gp_base64"], validate=True)
        score = import_gp(gp)
        assert [n["base_midi"] for n in score["events"] if not n["tie"]] == [64, 67, 69]
        assert client.get("/api/v1/projects").json() == before
        created = client.post("/api/v1/projects", files={"file": ("audio-draft.gp", gp)})
        assert created.status_code == 200
        assert len(client.get("/api/v1/projects").json()) == len(before) + 1


def test_invalid_and_unauthorized_request_does_not_create_project(tmp_path):
    app = create_app(tmp_path / "library")
    headers = {"Authorization": f"Bearer {app.state.token}", "Content-Type": "audio/wav"}
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        route = "/api/v1/audio-draft?bpm=120&tuning=standard"
        assert client.post(route, content=b"broken").status_code == 401
        assert client.post(route, content=b"broken", headers=headers).status_code == 422
        assert client.post(route, content=b"broken", headers={**headers, "Origin": "https://example.com"}).status_code == 403
        assert client.post(route.replace("120", "999"), content=recording(), headers=headers).status_code == 422
        assert client.get("/api/v1/projects", headers=headers).json() == []
