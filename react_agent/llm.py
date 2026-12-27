"""The only module that calls the LLM API (OpenAI Responses API).

The conversation history is a list of Responses API input items. The agent builds its own items
with `user_message` and `tool_output`, and adds the model's items back exactly as they came.
"""

import json
import os
from dataclasses import dataclass, field

import openai

DEFAULT_MODEL = "gpt-6.2-sol"


class LLMError(Exception):
    """The model could not be reached or gave no usable reply."""


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict | str  # the raw text if the model wrote arguments that are not a JSON object


@dataclass
class Reply:
    stop_reason: str  # "done", "refusal", or why the reply was cut short
    text: str = ""
    thinking: str = ""  # OpenAI's summary of the model's reasoning, if it was requested
    calls: list = field(default_factory=list)
    items: list = field(default_factory=list)  # goes back into the history unchanged


def user_message(text: str) -> dict:
    return {"role": "user", "content": text}


def tool_output(call: ToolCall, text: str) -> dict:
    return {"type": "function_call_output", "call_id": call.id, "output": text}


def _parse_arguments(text: str) -> dict | str:
    try:
        arguments = json.loads(text or "{}")
    except ValueError:
        return text
    return arguments if isinstance(arguments, dict) else text


class OpenAILLM:
    def __init__(self, model: str = DEFAULT_MODEL, effort: str = "medium", summaries: bool = False):
        if not os.environ.get("OPENAI_API_KEY"):
            raise LLMError("No OpenAI API key found. Put it in the .env file: OPENAI_API_KEY=sk-...")
        self.model = model
        self.effort = effort
        self.summaries = summaries  # OpenAI may require a verified organization for these
        self.client = openai.OpenAI()

    def _create(self, **request):
        try:
            response = self.client.responses.create(
                model=self.model, max_output_tokens=16000, store=False, **request
            )
        except openai.AuthenticationError:
            raise LLMError("OpenAI rejected the API key; check OPENAI_API_KEY in .env")
        except openai.RateLimitError as error:
            if error.code == "insufficient_quota":
                raise LLMError("the OpenAI account has no credit left; check its billing page")
            raise LLMError("still rate limited after retries; try again later")
        except openai.APIStatusError as error:
            raise LLMError(f"OpenAI API error {error.status_code}: {error.message}")
        except openai.APIConnectionError:
            raise LLMError("cannot reach the OpenAI API; check your internet connection")
        except openai.OpenAIError as error:
            raise LLMError(str(error))
        if response.status == "failed":
            raise LLMError(f"OpenAI failed: {response.error.message if response.error else 'unknown'}")
        return response

    @staticmethod
    def _read(response) -> Reply:
        messages = [item for item in response.output if item.type == "message"]
        # Models may add progress notes ("commentary"); only the rest is the answer.
        parts = [part for m in messages if m.phase != "commentary" for part in m.content]
        if response.status != "completed":
            details = response.incomplete_details
            stop_reason = (details and details.reason) or response.status
        elif any(part.type == "refusal" for part in parts):
            stop_reason = "refusal"
        else:
            stop_reason = "done"
        # Tool calls are safe to run only when the reply is complete.
        calls = [
            ToolCall(item.call_id, item.name, _parse_arguments(item.arguments))
            for item in response.output
            if item.type == "function_call" and stop_reason == "done"
        ]
        return Reply(
            stop_reason=stop_reason,
            text="".join(part.text for part in parts if part.type == "output_text").strip(),
            thinking="\n".join(
                part.text for item in response.output if item.type == "reasoning" for part in item.summary
            ).strip(),
            calls=calls,
            items=list(response.output),
        )

    def step(self, system: str, history: list, tools: list, allow_tools: bool = True) -> Reply:
        reasoning = {"effort": self.effort}
        if self.summaries:
            reasoning["summary"] = "auto"
        return self._read(self._create(
            instructions=system,
            input=history,
            tools=tools,
            tool_choice="auto" if allow_tools else "none",
            reasoning=reasoning,
        ))

    def ask_json(self, system: str, prompt: str, schema: dict) -> dict:
        reply = self._read(self._create(
            instructions=system,
            input=prompt,
            reasoning={"effort": "low"},
            text={"format": {"type": "json_schema", "name": "answer", "schema": schema, "strict": True}},
        ))
        if reply.stop_reason != "done":
            raise LLMError(f"no usable JSON answer (stopped: {reply.stop_reason})")
        try:
            return json.loads(reply.text)
        except ValueError:
            raise LLMError("the model returned invalid JSON")
