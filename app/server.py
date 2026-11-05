from __future__ import annotations

import json
import mimetypes
import os
import re
from datetime import date
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from . import STATIC_DIR, TEMPLATES_DIR
from .db import clear_items, delete_item, ensure_database, fetch_items, insert_item, item_exists, update_item
from .services.analysis import analyze_timeline
from .services.intent import extract_intent
from .services.planner import iso_now, local_today, planner_summary

MAX_TITLE = 120
MAX_DETAILS = 1000


def _validate_payload(payload: object, *, patch: bool = False) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("JSON body must be an object")
    if patch:
        if not payload:
            raise ValueError("at least one field is required")
        unknown = set(payload) - {"is_completed", "priority"}
        if unknown:
            raise ValueError(f"unsupported field: {sorted(unknown)[0]}")
        if "is_completed" in payload and type(payload["is_completed"]) is not bool:
            raise ValueError("is_completed must be a boolean")
        if "priority" in payload and (not isinstance(payload["priority"], str) or payload["priority"] not in {"low", "medium", "high"}):
            raise ValueError("priority must be low, medium, or high")
        return payload
    payload = dict(payload)
    allowed = {"title", "item_kind", "details", "priority", "is_completed", "scheduled_date", "scheduled_time", "repeat_frequency"}
    unknown = set(payload) - allowed
    if unknown:
        raise ValueError(f"unsupported field: {sorted(unknown)[0]}")
    required = {"title", "item_kind"}
    missing = required - payload.keys()
    if missing:
        raise ValueError(f"required field missing: {sorted(missing)[0]}")
    if not isinstance(payload["title"], str) or not payload["title"].strip():
        raise ValueError("title must be a non-empty string")
    if len(payload["title"].strip()) > MAX_TITLE:
        raise ValueError(f"title must be at most {MAX_TITLE} characters")
    if "details" in payload and (not isinstance(payload["details"], str) or len(payload["details"]) > MAX_DETAILS):
        raise ValueError(f"details must be text of at most {MAX_DETAILS} characters")
    if not isinstance(payload["item_kind"], str) or payload["item_kind"] not in {"TASK", "HABIT", "EVENT"}:
        raise ValueError("item_kind must be TASK, HABIT, or EVENT")
    if "priority" in payload and (not isinstance(payload["priority"], str) or payload["priority"] not in {"low", "medium", "high"}):
        raise ValueError("priority must be low, medium, or high")
    if "is_completed" in payload and type(payload["is_completed"]) is not bool:
        raise ValueError("is_completed must be a boolean")
    if "repeat_frequency" in payload and (not isinstance(payload["repeat_frequency"], str) or payload["repeat_frequency"] not in {"daily", "weekly", "monthly"}):
        raise ValueError("repeat_frequency must be daily, weekly, or monthly")
    # Forms commonly submit empty values for controls that are hidden by item type.
    for key in ("scheduled_date", "scheduled_time"):
        if payload.get(key) == "":
            payload.pop(key)
    for key in ("scheduled_date",):
        if key in payload:
            if not isinstance(payload[key], str):
                raise ValueError(f"{key} must be YYYY-MM-DD")
            try:
                if date.fromisoformat(payload[key]).isoformat() != payload[key]:
                    raise ValueError
            except ValueError as exc:
                raise ValueError(f"{key} must be YYYY-MM-DD") from exc
    if "scheduled_time" in payload and (not isinstance(payload["scheduled_time"], str) or not re.fullmatch(r"\d{2}:\d{2}", payload["scheduled_time"]) or int(payload["scheduled_time"][:2]) > 23 or int(payload["scheduled_time"][3:]) > 59):
        raise ValueError("scheduled_time must be HH:MM")
    if payload["item_kind"] == "EVENT" and (not payload.get("scheduled_date") or not payload.get("scheduled_time")):
        raise ValueError("events require scheduled_date and scheduled_time")
    return payload


def _serialize_item(payload: dict, created_at: str | None = None) -> dict:
    title = payload["title"].strip()
    details = payload.get("details", "").strip()
    raw_text = f"{title}. {details}".strip(". ")
    intent = extract_intent(raw_text)
    kind = payload["item_kind"]
    scheduled_date = payload.get("scheduled_date") or local_today().isoformat()
    return {"item_kind": kind, "title": title, "details": details, "raw_text": raw_text, "intent_label": intent["intent_label"], "category": intent["category"], "confidence": intent["confidence"], "embedding": intent["embedding"], "priority": payload.get("priority", "medium"), "is_flagged": False, "is_completed": payload.get("is_completed", False), "scheduled_date": scheduled_date, "scheduled_time": payload.get("scheduled_time"), "repeat_frequency": payload.get("repeat_frequency", "daily" if kind == "HABIT" else "none"), "completed_at": iso_now() if payload.get("is_completed") else None, "created_at": created_at or iso_now()}


def _dashboard_payload() -> dict:
    items = fetch_items()
    return {"items": items, "planner": planner_summary(items), "analysis": analyze_timeline(items)}


class GoalPulseHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/":
            self._serve_file(TEMPLATES_DIR / "index.html", "text/html; charset=utf-8")
        elif path.startswith("/static/"):
            target = (STATIC_DIR / path.removeprefix("/static/")).resolve()
            if STATIC_DIR.resolve() not in target.parents:
                self._send_json({"ok": False, "data": None, "error": "Not found"}, HTTPStatus.NOT_FOUND)
            else:
                self._serve_file(target)
        elif path == "/api/items":
            self._send_json({"ok": True, "data": {"items": fetch_items()}, "error": None})
        elif path == "/api/dashboard":
            self._send_json({"ok": True, "data": _dashboard_payload(), "error": None})
        else:
            self._error("Not found", HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/api/seed":
            if fetch_items():
                self._send_json({"ok": False, "data": None, "error": "Demo data can only be loaded into an empty planner"}, HTTPStatus.CONFLICT)
                return
            clear_items()
            for title, kind, priority, done in [("Revise database notes", "TASK", "high", True), ("Morning run", "HABIT", "medium", False), ("Call family", "TASK", "low", False)]:
                insert_item(_serialize_item({"title": title, "item_kind": kind, "priority": priority, "is_completed": done}))
            self._send_json({"ok": True, "data": _dashboard_payload(), "error": None}, HTTPStatus.CREATED)
            return
        if path != "/api/items":
            self._error("Not found", HTTPStatus.NOT_FOUND)
            return
        try:
            item = _serialize_item(_validate_payload(self._read_json()))
        except ValueError as exc:
            self._error(str(exc), HTTPStatus.BAD_REQUEST)
            return
        item_id = insert_item(item)
        self._send_json({"ok": True, "data": {"id": item_id, "item": {**item, "id": item_id}, "dashboard": _dashboard_payload()}, "error": None}, HTTPStatus.CREATED)

    def do_PATCH(self) -> None:  # noqa: N802
        item_id = self._item_id()
        if item_id is None:
            return
        if not item_exists(item_id):
            self._error("Item not found", HTTPStatus.NOT_FOUND)
            return
        try:
            payload = _validate_payload(self._read_json(), patch=True)
        except ValueError as exc:
            self._error(str(exc), HTTPStatus.BAD_REQUEST)
            return
        fields = dict(payload)
        if "is_completed" in fields:
            fields["completed_at"] = iso_now() if fields["is_completed"] else None
            fields["is_completed"] = int(fields["is_completed"])
        update_item(item_id, fields)
        self._send_json({"ok": True, "data": _dashboard_payload(), "error": None})

    def do_DELETE(self) -> None:  # noqa: N802
        item_id = self._item_id()
        if item_id is None:
            return
        if not delete_item(item_id):
            self._error("Item not found", HTTPStatus.NOT_FOUND)
            return
        self._send_json({"ok": True, "data": _dashboard_payload(), "error": None})

    def _item_id(self) -> int | None:
        path = urlparse(self.path).path
        if not path.startswith("/api/items/"):
            self._error("Not found", HTTPStatus.NOT_FOUND)
            return None
        try:
            item_id = int(path.rsplit("/", 1)[-1])
            if item_id < 1:
                raise ValueError
            return item_id
        except ValueError:
            self._error("Invalid item id", HTTPStatus.BAD_REQUEST)
            return None

    def log_message(self, format: str, *args) -> None:
        return

    def _read_json(self) -> object:
        try:
            length = int(self.headers.get("Content-Length", "0"))
            return json.loads(self.rfile.read(length).decode("utf-8")) if length else None
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("request body must contain valid JSON") from exc

    def _error(self, message: str, status: HTTPStatus) -> None:
        self._send_json({"ok": False, "data": None, "error": message}, status)

    def _send_json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _serve_file(self, file_path: Path, content_type: str | None = None) -> None:
        if not file_path.exists() or not file_path.is_file():
            self._error("Not found", HTTPStatus.NOT_FOUND)
            return
        data = file_path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type or mimetypes.guess_type(file_path.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def run_server(host: str | None = None, port: int = 5000) -> None:
    ensure_database()
    host = host or os.environ.get("GOALPULSE_HOST", "127.0.0.1")
    server = ThreadingHTTPServer((host, port), GoalPulseHandler)
    print(f"GoalPulse running at http://{host}:{port}")
    server.serve_forever()
