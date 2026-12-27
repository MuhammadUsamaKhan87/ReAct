"""Web chatbot: python -m react_agent.web

A small server on the standard library. It serves the page in static/ and streams every event of
a run (thought, action, observation, ...) to the browser as one JSON object per line.
"""

import argparse
import json
import os
import sys
import threading
import traceback
import webbrowser
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from dotenv import load_dotenv

from .agent import Agent
from .llm import DEFAULT_MODEL, LLMError, OpenAILLM
from .memory import LessonStore
from .tools import default_toolbox

STATIC = Path(__file__).resolve().parent / "static"
FILES = {
    "/": ("index.html", "text/html"),
    "/style.css": ("style.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
}
MAX_QUESTION = 4000  # characters
MAX_CHATS = 50  # kept in memory; the least recently used is forgotten first


class Stopped(Exception):
    """The user pressed Stop, closed the page or sent a newer question."""


@dataclass
class Chat:
    history: list = field(default_factory=list)  # what the model sees
    turns: list = field(default_factory=list)  # what the page shows again after a reload
    latest: int = 0  # number of the newest run; older runs give up when they notice


class ChatServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port: int, llm, lessons: LessonStore):
        super().__init__(("127.0.0.1", port), Handler)  # reachable from this computer only
        self.llm = llm
        self.lessons = lessons
        self.tools = default_toolbox()
        self.chats: OrderedDict[str, Chat] = OrderedDict()
        self.lock = threading.Lock()

    def start_run(self, chat_id: str) -> tuple[Chat, int]:
        with self.lock:
            chat = self.chats.setdefault(chat_id, Chat())
            self.chats.move_to_end(chat_id)
            while len(self.chats) > MAX_CHATS:
                self.chats.popitem(last=False)
            chat.latest += 1
            return chat, chat.latest

    def answer(self, chat_id: str, question: str, send) -> None:
        """Run the agent, passing each event to `send`, and add the turn to the chat."""
        chat, number = self.start_run(chat_id)
        events = []

        def show(kind: str, text: str, **extra) -> None:
            if chat.latest != number:
                raise Stopped
            event = {"kind": kind, "text": text, **extra}
            send(event)
            events.append(event)

        agent = Agent(self.llm, self.tools, self.lessons, show=show)
        result = agent.run(question, chat.history)
        show("answer", result.answer, status=result.status)
        with self.lock:
            if chat.latest == number:
                chat.history = result.history
                chat.turns.append({"question": question, "events": events})


class Handler(BaseHTTPRequestHandler):
    server: ChatServer

    def do_GET(self):
        if not self._is_local():
            return
        url = urlparse(self.path)
        if url.path in FILES:
            name, kind = FILES[url.path]
            self._reply(200, (STATIC / name).read_bytes(), kind)
        elif url.path == "/api/chat":
            chat = self.server.chats.get(parse_qs(url.query).get("id", [""])[0])
            self._reply_json(200, {"turns": chat.turns if chat else []})
        elif url.path == "/api/lessons":
            self._reply_json(200, [asdict(lesson) for lesson in list(self.server.lessons.lessons)])
        else:
            self._reply_json(404, {"error": "Not found"})

    def do_POST(self):
        if not self._is_local():
            return
        if self.path != "/api/chat":
            return self._reply_json(404, {"error": "Not found"})
        # Another website cannot send this content type here, so it cannot spend your credit.
        if self.headers.get_content_type() != "application/json":
            return self._reply_json(415, {"error": "Send JSON"})
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 100_000:
                raise ValueError
            body = json.loads(self.rfile.read(size))
            chat_id, question = body["id"], body["question"].strip()
            if not isinstance(chat_id, str) or not 0 < len(chat_id) <= 100 or not question:
                raise ValueError
        except (ValueError, KeyError, TypeError, AttributeError):
            return self._reply_json(400, {"error": "Invalid request"})
        if len(question) > MAX_QUESTION:
            return self._reply_json(400, {"error": f"Keep questions under {MAX_QUESTION} characters."})

        self._headers(200, "application/x-ndjson")
        try:
            self.server.answer(chat_id, question, self._send_event)
        except (Stopped, ConnectionError):
            pass
        except Exception:
            traceback.print_exc()
            try:
                self._send_event({"kind": "answer", "status": "failed",
                                  "text": "Something went wrong. The server window shows the details."})
            except ConnectionError:
                pass

    def _is_local(self) -> bool:
        """Refuse other host names, which a hostile site could point at this computer."""
        port = self.server.server_port
        if self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}"):
            return True
        self._reply_json(403, {"error": "Forbidden"})
        return False

    def _send_event(self, event: dict) -> None:
        self.wfile.write(json.dumps(event).encode() + b"\n")
        self.wfile.flush()

    def _headers(self, status: int, kind: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src data:; frame-ancestors 'none'")
        self.end_headers()

    def _reply(self, status: int, data: bytes, kind: str) -> None:
        self._headers(status, kind)
        self.wfile.write(data)

    def _reply_json(self, status: int, data) -> None:
        self._reply(status, json.dumps(data).encode(), "application/json")

    def log_message(self, *args):
        pass


def main() -> int:
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    parser = argparse.ArgumentParser(prog="react_agent.web", description="Web chatbot.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="do not open the page")
    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL") or DEFAULT_MODEL)
    parser.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--memory", type=Path, default=Path("lessons.json"), help="lesson file")
    options = parser.parse_args()
    try:
        llm = OpenAILLM(options.model, options.effort)
        server = ChatServer(options.port, llm, LessonStore(options.memory))
    except LLMError as error:
        print(error, file=sys.stderr)
        return 1
    except OSError as error:
        print(f"Cannot use port {options.port} ({error}). Try --port 8001.", file=sys.stderr)
        return 1
    address = f"http://127.0.0.1:{server.server_port}"
    print(f"Chatbot running at {address} (Ctrl+C to stop)", flush=True)
    if not options.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
