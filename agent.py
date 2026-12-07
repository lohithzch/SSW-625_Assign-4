"""Pythoner's controller: the model <-> tool action loop.

The model picks actions (tool calls); this controller validates them, runs the
real tools from tools.py, feeds the actual output back, and enforces limits.
Every step is recorded in a trace so the UI can show what really happened.

The model is reached through Google Gemini's OpenAI-compatible endpoint.
The API key is passed in by the caller (app.py reads it from Streamlit secrets
or an environment variable); it is never stored in source code.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

from prompts import (
    CASE_IDS,
    EVIDENCE_NUDGE,
    FINAL_CALL_MESSAGE,
    SYSTEM_PROMPT,
    TOOL_LIMIT_MESSAGE,
    build_user_message,
    missing_evidence_message,
)
from tools import TOOL_DESCRIPTIONS, inspect_case, run_checks

# run_checks starts pytest in a subprocess that inherits this environment. Some
# hosts (e.g. the Streamlit server) make pytest emit terminal color codes, which
# clutter the trace and waste model tokens. PY_COLORS=0 turns them off.
os.environ["PY_COLORS"] = "0"

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_MODEL = "gemini-3.5-flash"

# Both must succeed before a normal investigation of a case may conclude.
REQUIRED_EVIDENCE = ("inspect_case", "run_checks")
MAX_EVIDENCE_NUDGES = 2

# Tools the model is allowed to call, mapped to the real functions.
TOOL_FUNCTIONS: dict[str, Callable[[str], dict]] = {
    "inspect_case": inspect_case,
    "run_checks": run_checks,
}

# Tool schemas in the OpenAI "tools" format, built from tools.py's descriptions.
OPENAI_TOOLS = [{"type": "function", "function": spec} for spec in TOOL_DESCRIPTIONS]


@dataclass
class AgentConfig:
    model: str = DEFAULT_MODEL
    max_model_calls: int = 5   # model requests per user request (assignment limit)
    max_tool_calls: int = 4    # tool executions per user request
    temperature: float = 0.2
    request_timeout: float = 120.0  # seconds per model request (slow final answers need room)


@dataclass
class TraceStep:
    kind: str    # "model" | "tool" | "controller" | "final" | "error"
    title: str
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentResult:
    status: str  # "answered" | "limit_reached" | "error"
    answer: str
    trace: list[TraceStep]
    model_calls: int
    tool_calls: int

    def to_dict(self) -> dict:
        return asdict(self)


class ModelServiceError(Exception):
    """The model service could not be reached or refused the request."""


# A completer sends the conversation to a model and returns a normalised reply:
# {"content": str, "tool_calls": [{"id", "name", "arguments"}], "raw": dict}
# where "raw" is the assistant message to append to the conversation as-is.
Completer = Callable[[list[dict], list[dict], str], dict]


# --------------------------------------------------------------------------
# Model access (Gemini through the OpenAI-compatible API)
# --------------------------------------------------------------------------

def make_gemini_completer(api_key: str | None, config: AgentConfig) -> Completer:
    """Return a function that calls Gemini, translating SDK errors to ModelServiceError."""
    if not api_key:
        raise ModelServiceError(
            "No Gemini API key is configured. Set GEMINI_API_KEY in the app's secrets "
            "or as an environment variable."
        )

    import openai  # imported here so the rest of the module works without the SDK

    client = openai.OpenAI(
        api_key=api_key,
        base_url=GEMINI_BASE_URL,
        timeout=config.request_timeout,
        max_retries=1,
    )

    def complete(messages: list[dict], tools: list[dict], tool_choice: str) -> dict:
        try:
            response = client.chat.completions.create(
                model=config.model,
                messages=messages,
                tools=tools,
                tool_choice=tool_choice,
                temperature=config.temperature,
            )
        except (openai.AuthenticationError, openai.PermissionDeniedError) as exc:
            raise ModelServiceError(
                "The model service rejected the API key (authentication failed)."
            ) from exc
        except openai.RateLimitError as exc:
            raise ModelServiceError(
                "The model service is rate-limiting requests or the free-tier quota is "
                "used up. Wait a minute and try again."
            ) from exc
        except openai.NotFoundError as exc:
            raise ModelServiceError(
                f"The model '{config.model}' was not found. Check the GEMINI_MODEL setting."
            ) from exc
        except openai.APITimeoutError as exc:
            raise ModelServiceError("The model service did not respond in time.") from exc
        except openai.APIConnectionError as exc:
            raise ModelServiceError(
                "Could not connect to the model service. Check the network connection."
            ) from exc
        except openai.APIStatusError as exc:
            text = _short_error_text(exc)
            if "api key" in text.lower():
                raise ModelServiceError(
                    "The model service rejected the API key (it is not valid)."
                ) from exc
            raise ModelServiceError(
                f"The model service returned an error (HTTP {exc.status_code}): {text}"
            ) from exc
        except openai.OpenAIError as exc:
            raise ModelServiceError(f"The model request failed: {exc.__class__.__name__}.") from exc

        if not response.choices:
            raise ModelServiceError("The model service returned no reply.")
        message = response.choices[0].message
        tool_calls = [
            {
                "id": call.id or f"call_{index}",
                "name": call.function.name,
                "arguments": call.function.arguments or "{}",
            }
            for index, call in enumerate(message.tool_calls or [])
        ]
        # model_dump keeps provider extras (e.g. Gemini thought signatures) that
        # must be sent back unchanged on the next request.
        raw = message.model_dump(exclude_none=True)
        for index, call in enumerate(raw.get("tool_calls", [])):
            call["id"] = tool_calls[index]["id"]
        return {
            "content": message.content or "",
            "tool_calls": tool_calls,
            "raw": raw,
            "finish_reason": response.choices[0].finish_reason,
        }

    return complete


def _short_error_text(exc: Exception, limit: int = 200) -> str:
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        error = body.get("error", body)
        text = error.get("message") if isinstance(error, dict) else str(error)
    elif isinstance(body, list) and body and isinstance(body[0], dict):
        text = body[0].get("error", {}).get("message", str(body[0]))
    else:
        text = str(exc)
    text = " ".join(str(text).split())
    return text[:limit] + ("..." if len(text) > limit else "")


# --------------------------------------------------------------------------
# Tool dispatch
# --------------------------------------------------------------------------

def execute_tool(name: str, raw_arguments: str) -> tuple[bool, dict]:
    """Validate and run one model-requested tool call. Returns (ok, result)."""
    if name not in TOOL_FUNCTIONS:
        return False, {"error": f"Unknown tool '{name}'. Available: {sorted(TOOL_FUNCTIONS)}."}
    try:
        arguments = json.loads(raw_arguments or "{}")
    except json.JSONDecodeError:
        return False, {"error": "Tool arguments were not valid JSON."}
    if not isinstance(arguments, dict):
        return False, {"error": "Tool arguments must be a JSON object."}
    case_id = arguments.get("case_id")
    if case_id not in CASE_IDS:
        return False, {"error": f"case_id must be one of {CASE_IDS}; got {case_id!r}."}
    try:
        return True, TOOL_FUNCTIONS[name](case_id)
    except Exception as exc:  # report tool failures to the model as observations
        return False, {"error": f"{name} failed: {exc.__class__.__name__}: {exc}"}


def summarize_tool_result(name: str, result: dict) -> str:
    """One-line summary of a tool result for the trace header."""
    if "error" in result:
        return "error: " + result["error"]
    if name == "run_checks":
        output = result.get("output", "").strip().splitlines()
        last = output[-1] if output else ""
        return f"status={result.get('status')}, exit_code={result.get('exit_code')} | {last}"
    if name == "inspect_case":
        return (
            f"{len(result.get('requirements', []))} requirements, "
            f"{len(result.get('source_code', '').splitlines())} source lines, "
            f"{len(result.get('test_code', '').splitlines())} test lines"
        )
    return "ok"


# --------------------------------------------------------------------------
# The action loop
# --------------------------------------------------------------------------

def run_agent(
    request: str,
    complete: Completer,
    config: AgentConfig | None = None,
    case_hint: str | None = None,
    on_step: Callable[[TraceStep], None] | None = None,
) -> AgentResult:
    """Run one user request through the model <-> tool loop."""
    config = config or AgentConfig()
    trace: list[TraceStep] = []
    model_calls = 0
    tool_calls = 0
    nudged = False
    evidence_nudges = 0
    succeeded: set[str] = set()  # tools that ran without error

    def record(step: TraceStep) -> None:
        trace.append(step)
        if on_step:
            on_step(step)

    def finish(status: str, answer: str) -> AgentResult:
        kind = "error" if status == "error" else "final"
        record(TraceStep(kind, "Final answer" if kind == "final" else "Stopped", {"text": answer}))
        return AgentResult(status, answer, trace, model_calls, tool_calls)

    if not request or not request.strip():
        return finish("error", "Please type a request first.")
    if case_hint is not None and case_hint not in CASE_IDS:
        return finish("error", f"Unknown case '{case_hint}'.")

    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_message(request, case_hint)},
    ]

    while model_calls < config.max_model_calls:
        last_call = model_calls == config.max_model_calls - 1
        tool_choice = "auto"
        if last_call and model_calls > 0:
            tool_choice = "none"
            messages.append({"role": "user", "content": FINAL_CALL_MESSAGE})
            record(TraceStep("controller", "Last model call: tools disabled",
                             {"text": FINAL_CALL_MESSAGE}))

        model_calls += 1
        try:
            reply = complete(messages, OPENAI_TOOLS, tool_choice)
        except ModelServiceError as exc:
            return finish("error", f"Model service problem: {exc}")

        requested = reply["tool_calls"]
        record(TraceStep(
            "model",
            f"Model call {model_calls}: "
            + (", ".join(f"{c['name']}({c['arguments']})" for c in requested)
               if requested else "answered"),
            {"content": reply["content"], "tool_calls": requested},
        ))
        messages.append(reply["raw"])

        if requested:
            for call in requested:
                if tool_calls >= config.max_tool_calls:
                    result = {"error": TOOL_LIMIT_MESSAGE}
                    record(TraceStep("controller", f"Blocked {call['name']}: tool limit reached",
                                     {"arguments": call["arguments"]}))
                else:
                    tool_calls += 1
                    ok, result = execute_tool(call["name"], call["arguments"])
                    if ok and result.get("status") not in ("timeout",):
                        succeeded.add(call["name"])
                    record(TraceStep(
                        "tool",
                        f"Tool {tool_calls}: {call['name']} -> {summarize_tool_result(call['name'], result)}",
                        {"name": call["name"], "arguments": call["arguments"], "ok": ok, "result": result},
                    ))
                messages.append({
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": json.dumps(result),
                })
            continue

        answer = reply["content"].strip()
        if not answer:
            return finish("error", "The model returned an empty reply.")

        # Observation check: don't accept a conclusion with zero evidence
        # without giving the model one chance to gather it.
        if tool_calls == 0 and not nudged and model_calls < config.max_model_calls:
            nudged = True
            messages.append({"role": "user", "content": EVIDENCE_NUDGE})
            record(TraceStep("controller", "No evidence gathered yet: asked the model to check",
                             {"text": EVIDENCE_NUDGE}))
            continue

        # Evidence check: once the run is about a case (a case was selected or a
        # tool was used), require both inspection and test evidence.
        missing = [name for name in REQUIRED_EVIDENCE if name not in succeeded]
        about_a_case = case_hint is not None or tool_calls > 0
        if about_a_case and missing:
            can_still_call = (model_calls < config.max_model_calls - 1
                              and tool_calls < config.max_tool_calls)
            if evidence_nudges < MAX_EVIDENCE_NUDGES and can_still_call:
                evidence_nudges += 1
                note = missing_evidence_message(missing)
                messages.append({"role": "user", "content": note})
                record(TraceStep("controller",
                                 f"Missing evidence ({', '.join(missing)}): asked the model to check",
                                 {"text": note}))
                continue
            answer += ("\n\n> ⚠️ **Controller note:** this answer was given without successful "
                       f"{' and '.join(missing)}, so it is not backed by complete evidence.")

        return finish("answered", answer)

    return finish(
        "limit_reached",
        f"Stopped after {config.max_model_calls} model calls without a final answer. "
        "The trace above shows the evidence gathered so far.",
    )


def config_from_env() -> AgentConfig:
    return AgentConfig(model=os.environ.get("GEMINI_MODEL", DEFAULT_MODEL))


if __name__ == "__main__":
    # Quick command-line check:  python agent.py "Check the calculator" calculator
    import sys

    cfg = config_from_env()
    text = sys.argv[1] if len(sys.argv) > 1 else "Does the calculator meet its requirements?"
    hint = sys.argv[2] if len(sys.argv) > 2 else None
    try:
        completer = make_gemini_completer(os.environ.get("GEMINI_API_KEY"), cfg)
    except ModelServiceError as error:
        sys.exit(str(error))
    outcome = run_agent(text, completer, cfg, hint,
                        on_step=lambda s: print(f"[{s.kind}] {s.title}"))
    print("\n" + outcome.answer)
