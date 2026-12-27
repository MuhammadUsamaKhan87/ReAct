import io
import json
import urllib.error

import pytest

from react_agent import tools
from react_agent.tools import ToolError, calculator, default_toolbox


@pytest.mark.parametrize("expression, answer", [
    ("0.1 + 0.2", "0.3"),
    ("2 ** 100", "1267650600228229401496703205376"),
    ("1 / 8", "0.125"),
    ("-1 / 8", "-0.125"),
    ("1 / 200", "0.005"),
    ("(330 - 93) * 1.5", "355.5"),
    ("-7 // 2", "-4"),
    ("sqrt(144)", "12"),
    ("round(2.567, 2)", "2.57"),
    ("max(3, 9, 4)", "9"),
    ("1_000 * 3", "3000"),
    ("2 ** -2", "0.25"),
    ("1 / 3", "0.333333333333333 (rounded); exact fraction 1/3"),
])
def test_calculator_answers(expression, answer):
    assert calculator(expression) == f"{expression} = {answer}"


@pytest.mark.parametrize("expression", [
    "1 / 0", "9 ** 9 ** 9", "10 ** 5000", "factorial(5000)", "(-8) ** 0.5", "sqrt(-1)", "exp(9999)",
    "2 ^ 3", "1,000 + 1", "5 km * 2", "", "sqrt()", "True + 1", "__import__('os').system('echo hi')",
    "().__class__", "(" * 400, "2 ** 9000 / 3",
])
def test_calculator_rejects_cleanly(expression):
    with pytest.raises(ToolError) as caught:
        calculator(expression)
    assert caught.value.kind == "bad_input"


@pytest.mark.parametrize("name, arguments, complaint", [
    ("get_weather", {}, "missing required argument 'city'"),
    ("get_weather", {"city": "Rome", "forecast_days": "3"}, "must be of type integer"),
    ("get_weather", {"city": "Rome", "units": "F"}, "unknown argument 'units'"),
    ("calculator", {"expression": ""}, "is empty"),
    ("telescope", {}, "no tool called 'telescope'"),
])
def test_wrong_inputs_never_reach_the_tool(name, arguments, complaint):
    with pytest.raises(ToolError, match=complaint) as caught:
        default_toolbox().run(name, arguments)
    assert caught.value.kind == "bad_input"


def http_error(code):
    return urllib.error.HTTPError("http://x", code, "", {}, None)


def test_fetch_retries_temporary_failures(monkeypatch):
    outcomes = [http_error(503), TimeoutError("timed out"), io.BytesIO(json.dumps({"ok": 1}).encode())]

    def urlopen(request, timeout):
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(tools.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(tools.time, "sleep", lambda seconds: None)
    assert tools.fetch_json("http://x", {}) == {"ok": 1}


def test_fetch_does_not_retry_a_rejected_request(monkeypatch):
    calls = []

    def urlopen(request, timeout):
        calls.append(request)
        raise http_error(400)

    monkeypatch.setattr(tools.urllib.request, "urlopen", urlopen)
    with pytest.raises(ToolError, match="HTTP 400") as caught:
        tools.fetch_json("http://x", {})
    assert caught.value.kind == "api_failure" and len(calls) == 1
