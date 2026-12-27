import http.client
import json
import threading

import pytest
from test_agent import ScriptedLLM, answer, calc

from react_agent.memory import LessonStore
from react_agent.web import ChatServer


@pytest.fixture
def server(tmp_path):
    server = ChatServer(0, ScriptedLLM(), LessonStore(tmp_path / "lessons.json"))
    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def call(server, method, path, body=None, **headers):
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
    headers = {"Content-Type": "application/json", **headers}
    connection.request(method, path, json.dumps(body) if body is not None else None, headers)
    response = connection.getresponse()
    data = response.read().decode()
    connection.close()
    return response.status, data


def ask(server, question, chat="a"):
    status, data = call(server, "POST", "/api/chat", {"id": chat, "question": question})
    assert status == 200
    return [json.loads(line) for line in data.splitlines()]


def test_events_are_streamed_and_kept_for_reload(server):
    server.llm.replies = [calc("1 / 0"), calc("1 + 1"), answer("2")]
    events = ask(server, "1+1?")
    assert [event["kind"] for event in events] == [
        "thought", "action", "error", "reflection", "lesson", "thought", "action", "observation", "answer"]
    assert events[-1] == {"kind": "answer", "text": "2", "status": "answered"}
    saved = json.loads(call(server, "GET", "/api/chat?id=a")[1])
    assert saved == {"turns": [{"question": "1+1?", "events": events}]}
    assert len(json.loads(call(server, "GET", "/api/lessons")[1])) == 1


def test_follow_ups_continue_only_their_own_chat(server):
    server.llm.replies = [answer("one"), answer("two"), answer("three")]
    ask(server, "first")
    ask(server, "second")
    ask(server, "other", chat="b")
    sent = [[item["content"] for item in history] for history, _ in server.llm.sent]
    assert sent == [["first"], ["first", "second"], ["other"]]


def test_newer_question_replaces_a_run_still_in_progress(server):
    started, release = threading.Event(), threading.Event()
    normal_step = server.llm.step

    def slow_step(*args, **options):
        server.llm.step = normal_step
        started.set()
        release.wait(5)
        return answer("old")

    server.llm.step = slow_step
    server.llm.replies = [answer("new")]
    old = []
    thread = threading.Thread(target=lambda: old.extend(ask(server, "old question")))
    thread.start()
    started.wait(5)
    ask(server, "new question")
    release.set()
    thread.join(5)
    turns = json.loads(call(server, "GET", "/api/chat?id=a")[1])["turns"]
    assert old == [] and [turn["question"] for turn in turns] == ["new question"]


def test_crash_is_reported_to_the_page(server, capsys):
    server.llm.replies = []  # makes the scripted model raise IndexError
    assert ask(server, "q")[-1]["status"] == "failed"


@pytest.mark.parametrize("body", [{}, [], {"id": "a"}, {"id": "a", "question": " "}, {"id": 1, "question": "q"},
                                  {"id": "a", "question": "x" * 4001}])
def test_bad_requests_are_rejected(server, body):
    assert call(server, "POST", "/api/chat", body)[0] == 400


def test_other_sites_cannot_use_the_server(server):
    body = {"id": "a", "question": "q"}
    assert call(server, "POST", "/api/chat", body, **{"Content-Type": "text/plain"})[0] == 415
    assert call(server, "POST", "/api/chat", body, Host="evil.example")[0] == 403
    assert server.llm.sent == []


def test_only_the_page_files_are_served(server):
    for path in ("/", "/style.css", "/app.js"):
        assert call(server, "GET", path)[0] == 200
    for path in ("/.env", "/../web.py", "/static/app.js"):
        assert call(server, "GET", path)[0] == 404
