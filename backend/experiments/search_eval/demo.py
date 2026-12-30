"""Read-only local demo server for the offline music-search evaluation.

Usage:
    .venv/bin/python -m backend.experiments.search_eval.demo

Serves the page at http://127.0.0.1:5112/ and streams only the cohort tracks
referenced by the local demo payload under data/search_eval/demo.json.
"""
import argparse
import json
import os
from pathlib import Path

from flask import Flask, Response, abort, jsonify, request, send_file

DEFAULT_DATA = Path(__file__).resolve().parents[3] / "data" / "search_eval" / "demo.json"


def public_payload(data):
    """Return the browser payload without local filesystem paths."""
    public = {key: value for key, value in data.items() if key != "tracks"}
    public["tracks"] = {
        fp: {key: value for key, value in track.items() if key != "path"}
        for fp, track in data["tracks"].items()
    }
    return public


def create_app(data_path):
    data_path = Path(data_path)
    if not data_path.is_file():
        raise FileNotFoundError(
            f"demo data missing: {data_path}\n"
            "Build it with: python -m backend.experiments.search_eval.build_demo "
            "<aligned-folder>"
        )
    data = json.loads(data_path.read_text())
    public = public_payload(data)
    html = (Path(__file__).with_name("demo.html")).read_text()
    app = Flask(__name__)
    app.json.sort_keys = False

    @app.route("/")
    def index():
        return Response(html, mimetype="text/html; charset=utf-8")

    @app.route("/api/demo")
    def api_demo():
        return jsonify(public)

    @app.route("/audio/<fingerprint>")
    def audio(fingerprint):
        track = data["tracks"].get(fingerprint)
        if not track:
            abort(404)
        path = track.get("path", "")
        if not os.path.isfile(path):
            abort(404)
        return send_file(path, mimetype="audio/mpeg", conditional=True)

    @app.route("/healthz")
    def healthz():
        return jsonify({"ok": True})

    return app


def main(host="127.0.0.1", port=5112, data=DEFAULT_DATA):
    app = create_app(data)
    print(f"Search evaluation demo: http://{host}:{port}/")
    print("Press Ctrl+C to stop.")
    app.run(host=host, port=port, debug=False, threaded=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5112)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()
    main(args.host, args.port, args.data)
