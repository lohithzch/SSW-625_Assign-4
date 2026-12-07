"""Prompts for Pythoner, the Developer Buddy.

The main system prompt lives in system_prompt.txt; the short controller messages
sent to the model during a run live here.
"""
from pathlib import Path

BUDDY_NAME = "Pythoner"

BUDDY_TAGLINE = (
    "A careful developer buddy that checks small Python cases against their "
    "written requirements, using real code and real test output."
)

# The cases the tools can open. Mirrors case_requirements.json.
CASE_IDS = ["calculator", "task_counter", "average"]

# The system prompt is stored in system_prompt.txt so it can be read and
# reviewed on its own. It is loaded once at import time.
SYSTEM_PROMPT = (Path(__file__).resolve().parent / "system_prompt.txt").read_text()


def build_user_message(request: str, case_hint: str | None) -> str:
    """Wrap the user's request with the case selected in the UI, if any."""
    request = request.strip()
    if case_hint:
        return f"Selected case: {case_hint}\n\nRequest: {request}"
    return f"Selected case: none (work it out from the request)\n\nRequest: {request}"


# Sent once by the controller if the model tries to conclude about a case
# without having gathered any tool evidence.
EVIDENCE_NUDGE = (
    "Controller note: you have not called any tool yet, so you have no evidence. "
    "If this request is about one of the bundled cases, call inspect_case and run_checks "
    "before concluding. If it is not about a case, or you need the user to pick one, "
    "reply to the user now without calling tools."
)

# Returned to the model in place of a tool result once the tool budget is used up.
TOOL_LIMIT_MESSAGE = (
    "Controller note: the tool-call limit for this request has been reached; this call was "
    "not run. Give your final answer using only the evidence you already have, and say what "
    "you could not check."
)

# Added before the last allowed model call so the model wraps up.
FINAL_CALL_MESSAGE = (
    "Controller note: this is your last model call for this request. Do not call tools. "
    "Give your final answer now from the evidence you already have, and say what you could not check."
)

EXAMPLE_REQUESTS = [
    "Does the calculator meet its requirements? Show me the evidence.",
    "Check task_counter against its requirements.",
    "My friend says divide(7, 2) works fine. Is that true?",
]


def missing_evidence_message(missing: list[str]) -> str:
    """Sent by the controller if the model concludes about a case before both tools ran."""
    return (
        "Controller note: a normal investigation needs both the inspection and the test "
        f"evidence, and you have not yet successfully run: {', '.join(missing)}. "
        "Call it now before giving your final answer."
    )
