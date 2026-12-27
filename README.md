# ReAct and reflection agent from scratch

An AI agent in plain Python, with no agent framework. It answers multi-step questions by looping
through think, act and observe. When a step fails, it reflects on the cause, changes its approach
and saves the lesson for later runs.

The only runtime dependencies are `openai`, the client library for the OpenAI API, and
`python-dotenv`, which reads the `.env` file. The loop, tool validation, memory and reflection are
all in this repository.

## Setup

Needs Python 3.10 or newer.

```
python -m venv .venv
.venv\Scripts\activate            # Windows; on Linux or macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and put your [OpenAI API key](https://platform.openai.com/api-keys) in it:

```
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-6.2-sol
```

`.env` is ignored by git; never commit it. OpenAI bills API use per token, separately from a ChatGPT
subscription. Wikipedia and Open-Meteo (weather) need no key.

## Chatbot

```
python -m react_agent.web
```

This opens http://127.0.0.1:8000 in your browser. You can ask follow-up questions, watch each step
live, stop a run, and see the lessons learned so far. Only this computer can reach the page.
Conversations live in the server's memory: they survive a page reload but not a server restart.
Options: `--port`, `--no-browser`, and `--model`, `--effort` and `--memory` as below.

## Command line

```
python -m react_agent "How many times taller is the Burj Khalifa than the Eiffel Tower?"
python -m react_agent                # ask several questions, each starting fresh
python -m react_agent --lessons      # list what it has learned
```

| Option | Meaning |
|---|---|
| `--verbose` | Also show the model's thinking summary and full tool results (OpenAI may require a verified organization for summaries) |
| `--max-steps N` | Most rounds of tool use (default 12) |
| `--effort LEVEL` | `low` to `max`: more effort is slower and costs more (default `medium`) |
| `--model ID` | Model to use (default: `OPENAI_MODEL` from `.env`, else `gpt-6.2-sol`) |
| `--memory FILE` | Lesson file (default `lessons.json` in the current folder) |

## How it works

```
question + relevant lessons
        |
        v
   +-> Thought and Action  (model picks a tool) ----> Final answer
   |        |
   |        v
   |   Observation  (tool runs)
   |        |
   |        +-- success ------------------------------+
   |        |                                         |
   |        +-- failure -> Reflection -> save lesson -+
   |                                                  |
   +--------------------------------------------------+
```

| File | Role |
|---|---|
| `react_agent/agent.py` | The loop, repeat detection and stopping rules |
| `react_agent/tools.py` | Calculator, Wikipedia search and page, weather; input validation |
| `react_agent/reflection.py` | Diagnoses a failure and proposes the next step and a lesson |
| `react_agent/memory.py` | Memory for the current task, and lessons kept on disk |
| `react_agent/web.py` | Web server for the chatbot; streams each step to the page |
| `react_agent/static/` | The chatbot page: HTML, CSS and JavaScript, no libraries |
| `react_agent/llm.py` | The only code that calls the LLM; replace it to use another provider |

**Thoughts.** Every tool takes a `reason` argument, which the model fills with one sentence on why
the call is next. That sentence is the Thought you see.

**Failures that trigger reflection**

| Kind | Example |
|---|---|
| `bad_input` | Missing or mistyped argument, unknown tool, invalid expression |
| `not_found` | No such article or city |
| `api_failure` | Service still down after three attempts, or request rejected |
| `loop` | The exact same call made again |
| `tool_crash` | A bug inside a tool |

**Stopping.** After four rounds in a row with nothing but failures, or at the step limit, the agent
must give its best answer and say what is missing.

**Lessons.** Only lessons that would help future runs are saved, so a brief outage does not teach
the agent to avoid a tool. Near-duplicates are merged and counted, and the eight most relevant
lessons are added to each new question. Delete `lessons.json` to start over.

## Limits

- Repeat detection catches identical calls. Reworded searches for the same thing are only stopped by
  the step limit.
- Lessons are advice to the model, so they make a repeated mistake less likely, not impossible.
- Each reflection is one extra model call.

## Tests

```
pip install -r requirements-dev.txt
pytest
```

The tests use a scripted model and a local stand-in for the API, so they need no key or network.
