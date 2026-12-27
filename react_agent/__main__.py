"""Command line: python -m react_agent "your question" """

import argparse
import os
import sys
import textwrap
from pathlib import Path

from dotenv import load_dotenv

from .agent import Agent
from .llm import DEFAULT_MODEL, LLMError, OpenAILLM
from .memory import LessonStore
from .tools import default_toolbox

LABELS = {
    "recall": ("Lessons recalled", "35"),
    "thinking": ("Thinking", "90"),
    "thought": ("Thought", "36"),
    "action": ("Action", "33"),
    "observation": ("Observation", "32"),
    "error": ("Error", "31"),
    "reflection": ("Reflection", "35"),
    "lesson": ("Lesson saved", "35"),
    "stop": ("Stopping", "31"),
    "answer": ("Final answer", "1"),
}


def make_printer(verbose: bool, color: bool):
    def show(kind: str, text: str) -> None:
        if kind == "thinking" and not verbose:
            return
        if kind == "observation" and not verbose and len(text) > 600:
            text = text[:600] + " ... (shortened on screen; --verbose shows all)"
        label, code = LABELS[kind]
        if kind == "thought":
            print()
        print(f"\033[{code}m{label}:\033[0m" if color else f"{label}:")
        print(textwrap.indent(text, "  "), flush=True)

    return show


def main() -> int:
    # Real environment variables win over the .env file.
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    parser = argparse.ArgumentParser(prog="react_agent", description="ReAct agent with reflection.")
    parser.add_argument("question", nargs="?", help="leave out to ask several questions in a row")
    parser.add_argument("--verbose", action="store_true", help="show thinking and full tool results")
    parser.add_argument("--max-steps", type=int, default=12, help="most rounds of tool use")
    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL") or DEFAULT_MODEL)
    parser.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--memory", type=Path, default=Path("lessons.json"), help="lesson file")
    parser.add_argument("--lessons", action="store_true", help="list saved lessons and exit")
    options = parser.parse_args()
    if options.max_steps < 1:
        parser.error("--max-steps must be at least 1")

    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")

    lessons = LessonStore(options.memory)
    if options.lessons:
        for lesson in lessons.lessons:
            print(f"- [{lesson.tool}, seen {lesson.times_seen}x] {lesson.text}")
        if not lessons.lessons:
            print("No lessons saved yet.")
        return 0

    show = make_printer(options.verbose, sys.stdout.isatty())
    try:
        llm = OpenAILLM(options.model, options.effort, summaries=options.verbose)
    except LLMError as error:
        print(error, file=sys.stderr)
        return 1
    agent = Agent(llm, default_toolbox(), lessons, options.max_steps, show=show)

    def ask(question: str) -> int:
        result = agent.run(question)
        print()
        show("answer", result.answer)
        return 0 if result.status == "answered" else 1

    if options.question:
        return ask(options.question)
    print("Ask a question, or press Enter on an empty line to quit. Each question starts fresh.")
    while question := input("\n> ").strip():
        ask(question)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (KeyboardInterrupt, EOFError):
        sys.exit(130)
