"""Task memory (this question) and lesson memory (kept on disk between runs)."""

import json
import os
import re
import threading
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class Step:
    number: int
    thought: str
    tool: str
    arguments: dict
    result: str
    error: str = ""  # the failure kind, empty on success

    @property
    def key(self) -> str:
        """Identical calls have identical keys, whatever the order of their arguments."""
        return f"{self.tool} {json.dumps(self.arguments, sort_keys=True)}"


class TaskMemory:
    """Everything done so far for the current question."""

    def __init__(self, question: str):
        self.question = question
        self.steps: list[Step] = []

    def earlier(self, key: str) -> list[Step]:
        return [step for step in self.steps if step.key == key]

    def transcript(self, last: int = 8) -> str:
        return "\n".join(
            f"Step {s.number}: {s.key}\n  {'FAILED (' + s.error + ')' if s.error else 'OK'}: {s.result[:400]}"
            for s in self.steps[-last:]
        )


@dataclass
class Lesson:
    text: str
    tool: str
    question: str  # the question that taught it, used to judge relevance later
    times_seen: int = 1


def _words(text: str) -> set:
    return {word for word in re.findall(r"\w+", text.lower()) if len(word) > 2}


class LessonStore:
    MAX_LESSONS = 50

    def __init__(self, path):
        self.path = Path(path)
        self.lessons: list[Lesson] = []
        self._lock = threading.Lock()  # the web server answers several chats at once
        if self.path.exists():
            try:
                self.lessons = [Lesson(**item) for item in json.loads(self.path.read_text("utf-8"))]
            except (ValueError, TypeError):
                # Keep the unreadable file for inspection instead of overwriting it.
                os.replace(self.path, self.path.with_suffix(".corrupt"))

    def add(self, text: str, tool: str, question: str) -> Lesson:
        """Save a lesson. A near-duplicate only raises the count of the one already known."""
        with self._lock:
            return self._add(text, tool, question)

    def _add(self, text: str, tool: str, question: str) -> Lesson:
        new = _words(text)
        for lesson in self.lessons:
            old = _words(lesson.text)
            if lesson.tool == tool and len(new & old) >= 0.6 * len(new | old):
                lesson.times_seen += 1
                self._save()
                return lesson
        lesson = Lesson(text, tool, question)
        self.lessons.append(lesson)
        if len(self.lessons) > self.MAX_LESSONS:
            # Forget the least repeated lesson, oldest first, but never the one just learned.
            self.lessons.remove(min(self.lessons[:-1], key=lambda item: item.times_seen))
        self._save()
        return lesson

    def relevant(self, question: str, limit: int = 8) -> list[Lesson]:
        """The most useful lessons: shared words with the question first, then how often seen."""
        words = _words(question)
        overlap = lambda item: len(words & _words(f"{item.text} {item.question}"))
        return sorted(self.lessons, key=lambda i: (overlap(i), i.times_seen), reverse=True)[:limit]

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps([asdict(item) for item in self.lessons], indent=2, ensure_ascii=False), "utf-8"
        )
        os.replace(temporary, self.path)
