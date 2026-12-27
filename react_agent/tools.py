"""Tools the agent can use, and the registry that validates and runs them."""

import ast
import html
import json
import math
import operator
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable


class ToolError(Exception):
    """A tool failure the agent can read and recover from.

    kind is "bad_input" (the arguments were wrong), "not_found" (nothing matched)
    or "api_failure" (the remote service failed, so the same call may work later).
    """

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


# ---------------------------------------------------------------- calculator

MAX_BITS = 10_000  # about 3,000 digits: stops 9**9**9 from freezing the program

BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}


def _factorial(n):
    if n != int(n) or not 0 <= n <= 1000:
        raise ToolError("bad_input", "factorial needs a whole number from 0 to 1000")
    return math.factorial(int(n))


def _sqrt(x):
    """Exact for perfect squares, floating point otherwise."""
    if isinstance(x, Fraction) and x >= 0:
        top, bottom = math.isqrt(x.numerator), math.isqrt(x.denominator)
        if top * top == x.numerator and bottom * bottom == x.denominator:
            return Fraction(top, bottom)
    return math.sqrt(x)


# name -> (function, minimum arguments, maximum arguments)
FUNCTIONS = {
    "sqrt": (_sqrt, 1, 1),
    "abs": (abs, 1, 1),
    "round": (lambda x, digits=0: round(x, int(digits)), 1, 2),
    "floor": (math.floor, 1, 1),
    "ceil": (math.ceil, 1, 1),
    "min": (min, 1, 50),
    "max": (max, 1, 50),
    "factorial": (_factorial, 1, 1),
    "log": (math.log, 1, 2),
    "log10": (math.log10, 1, 1),
    "exp": (math.exp, 1, 1),
    "sin": (math.sin, 1, 1),
    "cos": (math.cos, 1, 1),
    "tan": (math.tan, 1, 1),
}
CONSTANTS = {"pi": math.pi, "e": math.e}


def _power(base, exponent):
    if isinstance(base, Fraction) and isinstance(exponent, Fraction) and exponent.denominator == 1:
        size = max(base.numerator.bit_length(), base.denominator.bit_length())
        if size * abs(exponent) > MAX_BITS and abs(base) != 1 and base != 0:
            raise ToolError("bad_input", "the result of ** is too large to compute")
        return base ** int(exponent)
    result = float(base) ** float(exponent)
    if isinstance(result, complex):
        raise ToolError("bad_input", "the result is not a real number")
    return result


def _evaluate(node, source):
    """Walk the syntax tree. Only arithmetic is handled, so no code can be executed."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        # Read the digits as typed: 0.1 becomes exactly 1/10, not its binary approximation.
        text = ast.get_source_segment(source, node).replace("_", "")
        value = Fraction(text) if re.fullmatch(r"[\d.]+", text) else Fraction(node.value)
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _evaluate(node.operand, source)
        value = -value if isinstance(node.op, ast.USub) else value
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        value = _power(_evaluate(node.left, source), _evaluate(node.right, source))
    elif isinstance(node, ast.BinOp) and type(node.op) in BINARY_OPS:
        value = BINARY_OPS[type(node.op)](_evaluate(node.left, source), _evaluate(node.right, source))
    elif isinstance(node, ast.Name) and node.id in CONSTANTS:
        value = CONSTANTS[node.id]
    elif (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in FUNCTIONS
        and not node.keywords
    ):
        function, fewest, most = FUNCTIONS[node.func.id]
        if not fewest <= len(node.args) <= most:
            raise ToolError("bad_input", f"wrong number of arguments for {node.func.id}()")
        value = function(*[_evaluate(arg, source) for arg in node.args])
    else:
        part = ast.get_source_segment(source, node) or type(node).__name__
        raise ToolError(
            "bad_input",
            f"cannot evaluate {part!r}. Use numbers, + - * / // % ** ( ), pi, e and: "
            f"{', '.join(FUNCTIONS)}. Write numbers without commas, units or % signs, "
            "and use ** for powers.",
        )
    if isinstance(value, int):
        value = Fraction(value)
    if isinstance(value, Fraction):
        if max(value.numerator.bit_length(), value.denominator.bit_length()) > MAX_BITS:
            raise ToolError("bad_input", "a number in the calculation is too large")
    elif not math.isfinite(value):
        raise ToolError("bad_input", "the result is not a finite number")
    return value


def _format_number(value) -> str:
    if isinstance(value, float):
        return f"{value:.15g} (floating point)"
    if value.denominator == 1:
        return str(value.numerator)
    # A fraction has a finite decimal form only if its denominator is made of 2s and 5s.
    rest, places = value.denominator, 0
    while rest % 10 == 0:
        rest, places = rest // 10, places + 1
    for prime in (2, 5):
        while rest % prime == 0:
            rest, places = rest // prime, places + 1
    if rest == 1 and places <= 30:
        sign = "-" if value < 0 else ""
        digits = str(abs(value.numerator) * 10**places // value.denominator).rjust(places + 1, "0")
        return f"{sign}{digits[:-places]}.{digits[-places:]}".rstrip("0")
    try:
        text = f"{float(value):.15g} (rounded)"
    except OverflowError:
        raise ToolError("bad_input", "the result is too large to show as a decimal")
    exact = f"{value.numerator}/{value.denominator}"
    return f"{text}; exact fraction {exact}" if len(exact) <= 60 else text


def calculator(expression: str) -> str:
    source = expression.strip()
    if len(source) > 500:
        raise ToolError("bad_input", "the expression is longer than 500 characters")
    try:
        value = _evaluate(ast.parse(source, mode="eval").body, source)
        return f"{source} = {_format_number(value)}"
    except ToolError:
        raise
    except ZeroDivisionError:
        raise ToolError("bad_input", "division by zero")
    except SyntaxError as error:
        raise ToolError("bad_input", f"not a valid expression: {error.msg}")
    except (ValueError, TypeError, OverflowError, RecursionError, MemoryError) as error:
        raise ToolError("bad_input", f"cannot compute this: {error}")


# ---------------------------------------------------------------- public APIs


def fetch_json(url: str, params: dict, attempts: int = 3) -> dict:
    """GET a JSON document, retrying the failures that tend to clear up by themselves."""
    request = urllib.request.Request(
        f"{url}?{urllib.parse.urlencode(params)}", headers={"User-Agent": "react-agent-demo/1.0"}
    )
    host = urllib.parse.urlparse(url).netloc
    problem = ""
    for attempt in range(attempts):
        if attempt:
            time.sleep(2 ** (attempt - 1))
        try:
            with urllib.request.urlopen(request, timeout=15) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            problem = f"HTTP {error.code}"
            if error.code != 429 and error.code < 500:
                break
        except (OSError, ValueError) as error:  # network errors, timeouts, invalid JSON
            problem = str(error) or type(error).__name__
    raise ToolError("api_failure", f"{host} request failed: {problem}")


WIKIPEDIA = "https://en.wikipedia.org/w/api.php"
MAX_PAGE_CHARS = 5000


def wikipedia_search(query: str) -> str:
    data = fetch_json(
        WIKIPEDIA,
        {"action": "query", "list": "search", "srsearch": query, "srlimit": 5, "format": "json"},
    )
    if "error" in data:
        raise ToolError("bad_input", f"Wikipedia rejected the search: {data['error'].get('info')}")
    hits = data.get("query", {}).get("search", [])
    if not hits:
        raise ToolError("not_found", f"no Wikipedia article matches {query!r}")
    clean = lambda text: html.unescape(re.sub(r"<[^>]+>", "", text))
    return "\n".join(f"- {hit['title']}: {clean(hit['snippet'])}" for hit in hits)


def wikipedia_page(title: str, look_for: str = "") -> str:
    data = fetch_json(
        WIKIPEDIA,
        {
            "action": "query", "prop": "extracts", "explaintext": 1, "redirects": 1,
            "titles": title, "format": "json", "formatversion": 2,
        },
    )
    if "error" in data:
        raise ToolError("bad_input", f"Wikipedia rejected the title: {data['error'].get('info')}")
    pages = data.get("query", {}).get("pages", [])
    text = pages[0].get("extract", "") if pages else ""
    if not text:
        raise ToolError("not_found", f"no Wikipedia article is titled {title!r}")
    name = pages[0]["title"]
    words = [word for word in re.findall(r"\w+", look_for.lower()) if len(word) > 2]
    if words:
        paragraphs = [p for p in text.split("\n") if len(p) > 40]
        score = lambda p: sum(word in p.lower() for word in words)
        best = sorted((p for p in paragraphs if score(p)), key=score, reverse=True)
        if not best:
            raise ToolError("not_found", f"the article {name!r} never mentions {look_for!r}")
        text, note = "\n\n".join(best), f"paragraphs mentioning {look_for!r}, best match first"
    else:
        note = "from the start of the article"
    if len(text) > MAX_PAGE_CHARS:
        text = text[:MAX_PAGE_CHARS] + "\n[cut here: use look_for to read other parts]"
    return f"{name} ({note}):\n{text}"


WEATHER_CODES = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast", 45: "fog",
    48: "freezing fog", 51: "light drizzle", 53: "drizzle", 55: "heavy drizzle",
    56: "light freezing drizzle", 57: "freezing drizzle", 61: "light rain", 63: "rain",
    65: "heavy rain", 66: "light freezing rain", 67: "freezing rain", 71: "light snow",
    73: "snow", 75: "heavy snow", 77: "snow grains", 80: "light showers", 81: "showers",
    82: "violent showers", 85: "light snow showers", 86: "snow showers", 95: "thunderstorm",
    96: "thunderstorm with hail", 99: "thunderstorm with heavy hail",
}


def get_weather(city: str, forecast_days: int = 0) -> str:
    if not 0 <= forecast_days <= 7:
        raise ToolError("bad_input", "forecast_days must be from 0 to 7")
    places = fetch_json(
        "https://geocoding-api.open-meteo.com/v1/search", {"name": city, "count": 1}
    ).get("results")
    if not places:
        raise ToolError("not_found", f"the weather service knows no place called {city!r}")
    place = places[0]
    params = {
        "latitude": place["latitude"],
        "longitude": place["longitude"],
        "timezone": "auto",
        "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code",
    }
    if forecast_days:
        params["daily"] = (
            "temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code"
        )
        params["forecast_days"] = forecast_days
    data = fetch_json("https://api.open-meteo.com/v1/forecast", params)
    try:
        now = data["current"]
        where = ", ".join(filter(None, [place["name"], place.get("admin1"), place.get("country")]))
        lines = [
            f"{where} at {now['time']} local time: {now['temperature_2m']} °C, "
            f"{WEATHER_CODES.get(now['weather_code'], 'unknown conditions')}, "
            f"humidity {now['relative_humidity_2m']}%, wind {now['wind_speed_10m']} km/h"
        ]
        if forecast_days:
            day = data["daily"]
            for i, date in enumerate(day["time"]):
                lines.append(
                    f"{date}: {day['temperature_2m_min'][i]} to {day['temperature_2m_max'][i]} °C, "
                    f"{WEATHER_CODES.get(day['weather_code'][i], 'unknown conditions')}, "
                    f"rain chance {day['precipitation_probability_max'][i]}%"
                )
    except (KeyError, IndexError, TypeError) as error:
        raise ToolError("api_failure", f"unexpected answer from the weather service: {error!r}")
    return "\n".join(lines)


# ---------------------------------------------------------------- registry

REASON = {
    "type": "string",
    "description": "One short sentence for the user: what this call will find out and why it is next.",
}
PYTHON_TYPES = {"string": str, "integer": int}


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict  # name -> JSON schema with "type" and "description"
    required: list
    run: Callable[..., str]

    def schema(self) -> dict:
        """The definition sent to the model. Every tool also takes a `reason`, shown as the Thought."""
        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "strict": False,  # strict mode has no optional arguments; check() validates instead
            "parameters": {
                "type": "object",
                "properties": {"reason": REASON, **self.parameters},
                "required": ["reason", *self.required],
                "additionalProperties": False,
            },
        }

    def check(self, arguments: dict) -> None:
        problems = [f"missing required argument {n!r}" for n in self.required if n not in arguments]
        for name, value in arguments.items():
            if name not in self.parameters:
                problems.append(f"unknown argument {name!r}")
                continue
            wanted = self.parameters[name]["type"]
            if not isinstance(value, PYTHON_TYPES[wanted]) or isinstance(value, bool):
                problems.append(f"{name!r} must be of type {wanted}, got {value!r}")
            elif name in self.required and value == "":
                problems.append(f"{name!r} is empty")
        if problems:
            raise ToolError(
                "bad_input", f"{'; '.join(problems)}. {self.name} accepts: {', '.join(self.parameters)}"
            )


class Toolbox:
    def __init__(self, tools: list):
        self.tools = {tool.name: tool for tool in tools}

    def schemas(self) -> list:
        return [tool.schema() for tool in self.tools.values()]

    def run(self, name: str, arguments: dict) -> str:
        """Validate and run one call. Every failure comes out as a ToolError."""
        tool = self.tools.get(name)
        if tool is None:
            raise ToolError("bad_input", f"no tool called {name!r}. Available: {', '.join(self.tools)}")
        tool.check(arguments)
        try:
            return tool.run(**arguments)
        except ToolError:
            raise
        except Exception as error:  # a bug in one tool should not end the whole run
            raise ToolError("tool_crash", f"{name} crashed: {type(error).__name__}: {error}")


def default_toolbox() -> Toolbox:
    text = lambda description: {"type": "string", "description": description}
    return Toolbox([
        Tool(
            "calculator",
            "Evaluate an arithmetic expression. Whole numbers, decimals and fractions are exact; "
            "roots, logs and trigonometry (radians) use floating point.",
            {"expression": text("For example (324 - 93) * 1.5 or sqrt(2) ** 3. "
                                f"Functions: {', '.join(FUNCTIONS)}.")},
            ["expression"],
            calculator,
        ),
        Tool(
            "wikipedia_search",
            "Find English Wikipedia articles. Returns up to 5 titles with a short snippet.",
            {"query": text("Search words.")},
            ["query"],
            wikipedia_search,
        ),
        Tool(
            "wikipedia_page",
            "Read one English Wikipedia article by title. Long articles are cut, so pass look_for "
            "when you need one particular fact. Infoboxes and tables are not included.",
            {"title": text("Article title."),
             "look_for": text("Optional words; returns the paragraphs that mention them.")},
            ["title"],
            wikipedia_page,
        ),
        Tool(
            "get_weather",
            "Current weather for a city, plus an optional daily forecast. Metric units.",
            {"city": text("City or town name."),
             "forecast_days": {"type": "integer",
                               "description": "Days of forecast, 0 to 7, today included. Default 0."}},
            ["city"],
            get_weather,
        ),
    ])
