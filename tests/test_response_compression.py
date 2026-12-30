"""Server->client transport: gzip compression middleware behaviour."""

from __future__ import annotations

import gzip

from flask import Flask, Response, jsonify

from backend.factory import _register_compression


def _app() -> Flask:
    app = Flask(__name__)
    _register_compression(app)

    @app.route("/json")
    def json_route():
        return jsonify({"rows": ["x" * 200] * 20})

    @app.route("/small")
    def small_route():
        return "ok"

    @app.route("/stream")
    def stream_route():
        return Response("event: progress\ndata: {}\n\n", mimetype="text/event-stream")

    @app.route("/audio")
    def audio_route():
        return Response(b"\x00" * 4000, mimetype="audio/mpeg")

    return app


def test_gzips_compressible_responses_when_accepted():
    client = _app().test_client()
    res = client.get("/json", headers={"Accept-Encoding": "gzip, br"})
    assert res.status_code == 200
    assert res.headers.get("Content-Encoding") == "gzip"
    assert "Accept-Encoding" in res.headers.get("Vary", "")
    assert len(res.data) < 500
    assert gzip.decompress(res.data) == client.get("/json").get_data()


def test_plain_response_without_accept_encoding_and_small_body_untouched():
    client = _app().test_client()
    plain = client.get("/json")
    assert plain.headers.get("Content-Encoding") is None
    small = client.get("/small", headers={"Accept-Encoding": "gzip"})
    assert small.headers.get("Content-Encoding") is None
    assert small.get_data() == b"ok"


def test_never_buffers_sse_or_audio_responses():
    client = _app().test_client()
    headers = {"Accept-Encoding": "gzip"}
    assert client.get("/stream", headers=headers).headers.get("Content-Encoding") is None
    assert client.get("/audio", headers=headers).headers.get("Content-Encoding") is None
