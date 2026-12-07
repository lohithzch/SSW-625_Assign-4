"""Checks for Pythoner's controller loop, using a scripted fake model.

These test the controller (tool dispatch, limits, error handling), not the LLM.
The tool calls still run the real tools, so evidence comes from real pytest runs.
"""
import json

from agent import AgentConfig, ModelServiceError, execute_tool, run_agent


def tool_reply(name, case_id, call_id="c1"):
    args = json.dumps({"case_id": case_id})
    return {
        "content": "",
        "tool_calls": [{"id": call_id, "name": name, "arguments": args}],
        "raw": {"role": "assistant", "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": args}}]},
    }


def text_reply(text):
    return {"content": text, "tool_calls": [], "raw": {"role": "assistant", "content": text}}


class ScriptedModel:
    """Returns pre-written replies in order and records what it was sent."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, messages, tools, tool_choice):
        self.calls.append({"messages": [dict(m) for m in messages], "tool_choice": tool_choice})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def test_calculator_run_feeds_real_test_output_back_to_model():
    model = ScriptedModel([
        tool_reply("inspect_case", "calculator", "a"),
        tool_reply("run_checks", "calculator", "b"),
        text_reply("**Verdict:** does not meet the requirements."),
    ])
    result = run_agent("Check the calculator", model, AgentConfig())

    assert result.status == "answered"
    assert result.tool_calls == 2
    assert result.model_calls == 3
    tool_steps = [s for s in result.trace if s.kind == "tool"]
    assert [s.detail["name"] for s in tool_steps] == ["inspect_case", "run_checks"]
    checks = tool_steps[1].detail["result"]
    assert checks["status"] == "not_passed"
    assert "test_fractional_division" in checks["output"]
    # The model's last request contained the actual pytest output as a tool message.
    sent = model.calls[-1]["messages"]
    tool_messages = [m for m in sent if m["role"] == "tool"]
    assert tool_messages[-1]["tool_call_id"] == "b"
    assert "test_fractional_division" in json.loads(tool_messages[-1]["content"])["output"]


def test_task_counter_checks_pass():
    model = ScriptedModel([
        tool_reply("inspect_case", "task_counter", "a"),
        tool_reply("run_checks", "task_counter", "b"),
        text_reply("**Verdict:** meets the requirements."),
    ])
    result = run_agent("Check task_counter", model, AgentConfig(), case_hint="task_counter")
    tool_step = [s for s in result.trace if s.kind == "tool"][-1]
    assert tool_step.detail["result"]["status"] == "passed"
    assert result.status == "answered"


def test_invalid_case_id_is_rejected_without_running_anything():
    ok, result = execute_tool("run_checks", json.dumps({"case_id": "../../etc"}))
    assert not ok and "case_id must be one of" in result["error"]
    ok, result = execute_tool("delete_files", json.dumps({"case_id": "calculator"}))
    assert not ok and "Unknown tool" in result["error"]
    ok, result = execute_tool("run_checks", "not json")
    assert not ok


def test_tool_limit_blocks_extra_calls():
    model = ScriptedModel([tool_reply("inspect_case", "calculator")] * 3 + [text_reply("done")])
    result = run_agent("Check the calculator", model, AgentConfig(max_tool_calls=2))
    assert result.tool_calls == 2
    assert any(s.kind == "controller" and "tool limit" in s.title for s in result.trace)


def test_last_model_call_disables_tools():
    model = ScriptedModel([tool_reply("inspect_case", "calculator")] * 2 + [text_reply("summary")])
    result = run_agent("Check the calculator", model, AgentConfig(max_model_calls=3))
    assert model.calls[-1]["tool_choice"] == "none"
    assert result.status == "answered"


def test_answer_without_evidence_gets_one_nudge():
    model = ScriptedModel([
        text_reply("It is probably fine."),
        tool_reply("inspect_case", "calculator", "a"),
        tool_reply("run_checks", "calculator", "b"),
        text_reply("**Verdict:** does not meet the requirements."),
    ])
    result = run_agent("Is the calculator fine?", model, AgentConfig())
    assert any(s.kind == "controller" and "No evidence" in s.title for s in result.trace)
    assert result.answer.startswith("**Verdict:** does not meet")


def test_model_service_failure_is_reported_not_raised():
    model = ScriptedModel([ModelServiceError("Could not connect to the model service.")])
    result = run_agent("Check the calculator", model, AgentConfig())
    assert result.status == "error"
    assert "Could not connect" in result.answer


def test_missing_api_key_is_a_clear_error():
    from agent import make_gemini_completer
    try:
        make_gemini_completer(None, AgentConfig())
    except ModelServiceError as exc:
        assert "GEMINI_API_KEY" in str(exc)
    else:
        raise AssertionError("expected ModelServiceError")


def test_default_limits_match_assignment():
    config = AgentConfig()
    assert config.max_model_calls == 5 and config.max_tool_calls == 4


def test_conclusion_after_inspection_only_is_sent_back_for_tests():
    model = ScriptedModel([
        tool_reply("inspect_case", "calculator", "a"),
        text_reply("Looks like it divides correctly."),
        tool_reply("run_checks", "calculator", "b"),
        text_reply("**Verdict:** does not meet the requirements."),
    ])
    result = run_agent("Check it", model, AgentConfig(), case_hint="calculator")
    assert any(s.kind == "controller" and "Missing evidence (run_checks)" in s.title
               for s in result.trace)
    assert result.answer.startswith("**Verdict:** does not meet")
    assert result.model_calls <= 5 and result.tool_calls <= 4


def test_answer_without_full_evidence_is_labelled_when_budget_runs_out():
    model = ScriptedModel([text_reply("Probably fine.")] * 5)
    result = run_agent("Check it", model, AgentConfig(), case_hint="calculator")
    assert result.model_calls <= 5
    assert "not backed by complete evidence" in result.answer


def test_system_prompt_is_loaded_from_file():
    from pathlib import Path
    from prompts import SYSTEM_PROMPT
    text = (Path(__file__).resolve().parents[1] / "system_prompt.txt").read_text()
    assert SYSTEM_PROMPT == text and "inspect_case" in text
