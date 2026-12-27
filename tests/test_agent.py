import copy

from react_agent.agent import Agent
from react_agent.llm import LLMError, Reply, ToolCall
from react_agent.memory import LessonStore
from react_agent.tools import Tool, Toolbox, ToolError, default_toolbox

REFLECTION = {"diagnosis": "Used ^ for a power.", "next_step": "Use **.",
              "lesson": "In calculator, write powers with **.", "reusable": True}


class ScriptedLLM:
    """Plays back prepared replies and records what it was sent."""

    def __init__(self, *replies, reflection=REFLECTION):
        self.replies = list(replies)
        self.reflection = reflection
        self.sent = []
        self.reflections = 0

    def step(self, system, messages, tools, allow_tools=True):
        self.sent.append((copy.deepcopy(messages), allow_tools))
        return self.replies.pop(0)

    def ask_json(self, system, prompt, schema):
        self.reflections += 1
        if isinstance(self.reflection, Exception):
            raise self.reflection
        return self.reflection


def act(*calls):
    calls = [ToolCall(f"id{i}", name, {"reason": "because", **args}) for i, (name, args) in enumerate(calls)]
    return Reply("tool_use", calls=calls, items=[{"type": "function_call"}])


def calc(expression):
    return act(("calculator", {"expression": expression}))


def answer(text):
    return Reply("done", text=text)


def make(tmp_path, llm, tools=None, **options):
    return Agent(llm, tools or default_toolbox(), LessonStore(tmp_path / "lessons.json"), **options)


def test_result_reaches_the_model_and_answer_is_returned(tmp_path):
    llm = ScriptedLLM(calc("6 * 7"), answer("42"))
    result = make(tmp_path, llm).run("What is 6 times 7?")
    assert (result.answer, result.status) == ("42", "answered")
    assert llm.sent[1][0][1:] == [
        {"type": "function_call"},
        {"type": "function_call_output", "call_id": "id0", "output": "6 * 7 = 42"},
    ]
    assert llm.reflections == 0


def test_error_is_reflected_on_and_the_lesson_helps_the_next_run(tmp_path):
    llm = ScriptedLLM(calc("2 ^ 3"), calc("2 ** 3"), answer("8"))
    result = make(tmp_path, llm).run("2 to the power 3?")
    error, advice = llm.sent[1][0][-2:]
    assert error["output"].startswith("ERROR (bad_input)") and "Use **." in advice["content"]
    assert result.status == "answered" and len(result.new_lessons) == 1

    later = ScriptedLLM(answer("16"))
    make(tmp_path, later).run("2 to the power 4?")  # a new agent that reads the file from disk
    assert "write powers with **" in later.sent[0][0][0]["content"]


def test_one_off_failures_are_not_saved(tmp_path):
    llm = ScriptedLLM(calc("1 / 0"), answer("?"), reflection={**REFLECTION, "reusable": False})
    agent = make(tmp_path, llm)
    assert agent.run("q").new_lessons == [] and agent.lessons.lessons == []


def test_repeated_call_is_blocked(tmp_path):
    llm = ScriptedLLM(calc("1 + 1"), calc("1 + 1"), answer("2"))
    result = make(tmp_path, llm).run("q")
    assert [step.error for step in result.steps] == ["", "loop"]
    assert llm.reflections == 1


def test_api_failure_may_be_retried_once(tmp_path):
    runs = []

    def flaky():
        runs.append(1)
        raise ToolError("api_failure", "HTTP 503")

    tools = Toolbox([Tool("flaky", "", {}, [], flaky)])
    llm = ScriptedLLM(*[act(("flaky", {}))] * 3, answer("gave up"))
    result = make(tmp_path, llm, tools).run("q")
    assert [step.error for step in result.steps] == ["api_failure", "api_failure", "loop"]
    assert len(runs) == 2


def test_stuck_agent_is_asked_for_its_best_answer(tmp_path):
    llm = ScriptedLLM(*[calc("1 / 0")] * 4, answer("I could not work this out."))
    result = make(tmp_path, llm, max_failed_rounds=4).run("q")
    assert result.status == "incomplete" and len(result.steps) == 4
    messages, allow_tools = llm.sent[-1]
    assert not allow_tools and "No more tool calls" in messages[-1]["content"]


def test_follow_up_sees_the_conversation_but_not_failed_turns(tmp_path):
    llm = ScriptedLLM(answer("4"), Reply("refusal"), answer("5"))
    agent = make(tmp_path, llm)
    first = agent.run("2+2?")
    failed = agent.run("something refused", first.history)
    assert failed.history == first.history
    agent.run("plus one?", failed.history)
    assert [item["content"] for item in llm.sent[-1][0]] == ["2+2?", "plus one?"]


def test_step_limit(tmp_path):
    llm = ScriptedLLM(calc("1 + 1"), calc("1 + 2"), answer("partial"))
    assert make(tmp_path, llm, max_steps=2).run("q").status == "incomplete"


def test_parallel_calls_answer_in_one_message_with_one_reflection(tmp_path):
    llm = ScriptedLLM(act(("calculator", {"expression": "1 / 0"}), ("nope", {}),
                          ("calculator", {"expression": "1 + 1"})), answer("2"))
    make(tmp_path, llm).run("q")
    *outputs, advice = llm.sent[1][0][2:]
    assert [item["call_id"] for item in outputs] == ["id0", "id1", "id2"]
    assert [item["output"].startswith("ERROR") for item in outputs] == [True, True, False]
    assert advice["role"] == "user"
    assert llm.reflections == 1


def test_history_is_append_only(tmp_path):
    llm = ScriptedLLM(calc("1 / 0"), calc("1 + 1"), answer("2"))
    make(tmp_path, llm).run("q")
    histories = [messages for messages, _ in llm.sent]
    for before, after in zip(histories, histories[1:]):
        assert after[: len(before)] == before


def test_failed_reflection_does_not_stop_the_run(tmp_path):
    llm = ScriptedLLM(calc("1 / 0"), answer("done"), reflection=LLMError("overloaded"))
    assert make(tmp_path, llm).run("q").status == "answered"


def test_crashing_tool_is_contained(tmp_path):
    tools = Toolbox([Tool("bug", "", {}, [], lambda: {}["missing"])])
    llm = ScriptedLLM(act(("bug", {})), answer("done"))
    assert make(tmp_path, llm, tools).run("q").steps[0].error == "tool_crash"


def test_unreadable_arguments_are_an_error_the_agent_can_fix(tmp_path):
    broken = Reply("done", calls=[ToolCall("id0", "calculator", '{"expression": ')])
    result = make(tmp_path, ScriptedLLM(broken, calc("1 + 1"), answer("2"))).run("q")
    assert [step.error for step in result.steps] == ["bad_input", ""]


def test_cut_off_and_refused_replies_are_not_reported_as_answers(tmp_path):
    for reason in ("max_output_tokens", "refusal"):
        result = make(tmp_path, ScriptedLLM(Reply(reason, text="The answer is"))).run("q")
        assert result.status == "failed"


def test_lesson_store_merges_near_duplicates_and_survives_corruption(tmp_path):
    path = tmp_path / "lessons.json"
    store = LessonStore(path)
    store.add("In calculator, write powers with **.", "calculator", "q")
    store.add("In calculator, always write powers with **.", "calculator", "q")
    store.add("get_weather takes only a city name.", "get_weather", "weather in Rome")
    reloaded = LessonStore(path)
    assert [lesson.times_seen for lesson in reloaded.lessons] == [2, 1]
    assert reloaded.relevant("What is the weather in Oslo?")[0].tool == "get_weather"

    path.write_text("{broken", "utf-8")
    assert LessonStore(path).lessons == []
    assert (tmp_path / "lessons.corrupt").read_text("utf-8") == "{broken"
