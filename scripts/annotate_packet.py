#!/usr/bin/env python3
"""Open a local labeling page for one blinded packet or an adjudication sheet.

The page runs on this computer only (127.0.0.1) and saves every answer straight
back into the CSV. It never opens the automatic-label key.

Annotator:
    python scripts/annotate_packet.py --packet PATH/claims-annotator-a.csv --annotator A

Adjudicator (third person), with one packet for the item text:
    python scripts/annotate_packet.py --adjudication PATH/claims-adjudication.csv \
        --context PATH/claims-annotator-a.csv
"""

from __future__ import annotations

import argparse
import json
import secrets
import sys
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qs, urlparse


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "among-agents"))

from amongagents.validation.annotate import (  # noqa: E402
    AdjudicationStore,
    AnnotationError,
    PacketStore,
)


PAGE = ROOT / "among-agents" / "amongagents" / "validation" / "annotate_page.html"
MAX_BODY = 64 * 1024


def make_handler(store: Any, token: str):
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        server_version = "AmongUsAnnotate/1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, payload: Any) -> None:
            self._send(status, json.dumps(payload).encode("utf-8"), "application/json")

        def _authorized(self) -> bool:
            query = parse_qs(urlparse(self.path).query)
            supplied = self.headers.get("X-Annotate-Token") or (query.get("token") or [""])[0]
            return secrets.compare_digest(supplied, token)

        def do_GET(self) -> None:  # noqa: N802
            route = urlparse(self.path).path
            if not self._authorized():
                self._send(HTTPStatus.FORBIDDEN, b"Open the address printed in the terminal.", "text/plain")
                return
            if route == "/":
                page = PAGE.read_text(encoding="utf-8").replace("__TOKEN__", token)
                self._send(HTTPStatus.OK, page.encode("utf-8"), "text/html; charset=utf-8")
            elif route == "/api/state":
                with lock:
                    self._json(HTTPStatus.OK, store.snapshot())
            else:
                self._send(HTTPStatus.NOT_FOUND, b"Not found", "text/plain")

        def do_POST(self) -> None:  # noqa: N802
            if urlparse(self.path).path != "/api/save":
                self._send(HTTPStatus.NOT_FOUND, b"Not found", "text/plain")
                return
            if not self.headers.get("X-Annotate-Token") or not self._authorized():
                self._json(HTTPStatus.FORBIDDEN, {"error": "missing or wrong token"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0 or length > MAX_BODY:
                self._json(HTTPStatus.BAD_REQUEST, {"error": "empty or oversized request"})
                return
            try:
                payload = json.loads(self.rfile.read(length))
                answers = payload.get("answers", {})
                if not isinstance(answers, dict):
                    raise AnnotationError("answers must be an object")
                with lock:
                    if isinstance(store, AdjudicationStore):
                        item = store.update(str(payload["item_id"]), str(payload["field"]), answers)
                    else:
                        item = store.update(str(payload["item_id"]), answers)
                    snapshot = store.snapshot()
                self._json(
                    HTTPStatus.OK,
                    {"item": item, "complete_count": snapshot["complete_count"]},
                )
            except (AnnotationError, KeyError, json.JSONDecodeError) as error:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(error)})

    return Handler


def build_store(args: argparse.Namespace) -> Any:
    if args.adjudication:
        return AdjudicationStore(args.adjudication, context_packet=args.context)
    return PacketStore(args.packet, annotator=args.annotator)


def serve(store: Any, *, port: int, open_browser: bool) -> None:
    token = secrets.token_urlsafe(16)
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(store, token))
    url = f"http://127.0.0.1:{server.server_address[1]}/?token={token}"
    print(f"Labeling {store.path.name}: open {url}")
    print("Every answer is saved to the CSV as you go. Press Ctrl+C to stop.")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--packet", type=Path, help="An annotator's blinded packet CSV.")
    target.add_argument("--adjudication", type=Path, help="A disagreement sheet from analyze_human_validation.py.")
    parser.add_argument("--annotator", choices=["A", "B"], help="Refuse a packet that belongs to the other annotator.")
    parser.add_argument("--context", type=Path, help="Packet CSV that supplies item text when adjudicating.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)
    if args.packet and not args.annotator:
        parser.error("--annotator is required with --packet")
    try:
        store = build_store(args)
    except AnnotationError as error:
        parser.error(str(error))
    serve(store, port=args.port, open_browser=not args.no_browser)


if __name__ == "__main__":
    main()
