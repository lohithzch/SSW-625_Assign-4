"""Streamlit interface for Pythoner, the Developer Buddy.

Run locally:   python -m streamlit run app.py
Credentials:   GEMINI_API_KEY in .streamlit/secrets.toml (local) or the hosting
               platform's secrets settings, or as an environment variable.
               Optional: GEMINI_MODEL to override the default model.
"""
from __future__ import annotations

import json
import os
import uuid
from datetime import datetime

import streamlit as st

from agent import (
    DEFAULT_MODEL,
    AgentConfig,
    ModelServiceError,
    TraceStep,
    make_gemini_completer,
    run_agent,
)
from prompts import BUDDY_NAME, BUDDY_TAGLINE, CASE_IDS, EXAMPLE_REQUESTS

st.set_page_config(page_title=f"{BUDDY_NAME} · Developer Buddy", page_icon="🐍", layout="wide")

CASE_LABELS = {
    None: f"Let {BUDDY_NAME} work it out",
    "calculator": "calculator",
    "task_counter": "task_counter",
    "average": "average (optional case)",
}


def get_setting(name: str, default: str | None = None) -> str | None:
    """Read a setting from Streamlit secrets first, then the environment."""
    try:
        value = st.secrets.get(name)
    except Exception:  # no secrets file present
        value = None
    return value or os.environ.get(name) or default


def new_session() -> None:
    st.session_state.session_id = uuid.uuid4().hex[:8]
    st.session_state.runs = []
    st.session_state.pending_request = None


if "session_id" not in st.session_state:
    new_session()

config = AgentConfig(model=get_setting("GEMINI_MODEL", DEFAULT_MODEL))
api_key = get_setting("GEMINI_API_KEY")


# --------------------------------------------------------------------------
# Rendering helpers
# --------------------------------------------------------------------------

def render_step(step: TraceStep) -> None:
    """Show one trace step. Uses no expanders, so it can sit inside one."""
    detail = step.detail
    if step.kind == "model":
        st.markdown(f"🧠 **{step.title}**")
        if detail.get("content"):
            st.markdown("> " + detail["content"].strip().replace("\n", "\n> "))
    elif step.kind == "tool":
        st.markdown(f"🛠️ **{step.title}**")
        result = detail.get("result", {})
        if not detail.get("ok"):
            st.warning(result.get("error", "Tool call failed."))
        elif detail.get("name") == "run_checks":
            st.caption(f"Command: `{result.get('command', '')}`")
            st.code(result.get("output", ""), language="text", height=260)
        elif detail.get("name") == "inspect_case":
            st.markdown("Requirements:\n" + "\n".join(f"- {r}" for r in result.get("requirements", [])))
            st.code(result.get("source_code", ""), language="python", height=200)
            st.code(result.get("test_code", ""), language="python", height=200)
    elif step.kind == "controller":
        st.markdown(f"🚦 *Controller:* {step.title}")
    elif step.kind == "error":
        st.markdown(f"⛔ **{step.title}**")
    # "final" steps are shown as the answer itself, not repeated in the trace.


def render_answer(run: dict) -> None:
    if run["status"] == "answered":
        st.markdown(run["answer"])
    elif run["status"] == "limit_reached":
        st.warning(run["answer"])
    else:
        st.error(run["answer"])
    st.caption(
        f"Live run at {run['time']} · model `{run['model']}` · "
        f"{run['model_calls']} model call(s) · {run['tool_calls']} tool call(s)"
    )


def render_run(index: int, run: dict) -> None:
    with st.chat_message("user"):
        st.markdown(run["request"])
        st.caption(f"Case: {CASE_LABELS[run['case']]}")
    with st.chat_message("assistant", avatar="🐍"):
        render_answer(run)
        with st.expander(f"Trace: {len(run['trace'])} step(s)"):
            for step in run["trace"]:
                render_step(step)
        st.download_button(
            "Download trace (JSON)",
            data=json.dumps(
                {k: v for k, v in run.items() if k != "trace"}
                | {"trace": [vars(s) for s in run["trace"]],
                   "label": "Saved record of a live run, not a fresh run"},
                indent=2, default=str,
            ),
            file_name=f"pythoner_trace_{run['time'].replace(':', '')}.json",
            mime="application/json",
            key=f"download_{st.session_state.session_id}_{index}",
        )


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------

with st.sidebar:
    st.header(f"🐍 {BUDDY_NAME}")
    st.write(BUDDY_TAGLINE)
    st.markdown("**Mode:** live LLM. Every answer comes from a fresh model call; nothing is replayed.")
    st.markdown(f"**Model:** `{config.model}` (Google Gemini)")
    st.markdown(
        f"**Limits per request:** {config.max_model_calls} model calls, "
        f"{config.max_tool_calls} tool calls"
    )

    case_choice = st.selectbox(
        "Case",
        options=[None, *CASE_IDS],
        format_func=lambda c: CASE_LABELS[c],
        help="Pick a case, or name one in your request.",
    )

    st.divider()
    if st.button("Reset conversation", type="secondary", width="stretch"):
        new_session()
        st.rerun()
    st.caption(f"Session `{st.session_state.session_id}` · {len(st.session_state.runs)} request(s)")

    with st.expander("How it works"):
        st.markdown(
            f"""
1. You ask a question about a bundled case.
2. The model chooses an action: **inspect_case** (requirements, source, tests)
   or **run_checks** (runs the real pytest tests).
3. The controller validates the action, runs the tool, and returns the real output.
4. The model repeats until it can conclude, within the limits above.
5. {BUDDY_NAME} reports a verdict with evidence. Applying a fix, or changing a
   requirement or test, stays **your** decision.

Only the bundled cases can run. Code typed into this page is never executed.
"""
        )


# --------------------------------------------------------------------------
# Main area
# --------------------------------------------------------------------------

st.title(f"🐍 {BUDDY_NAME}")
st.write(
    "Ask whether a classroom case meets its written requirements. "
    f"{BUDDY_NAME} reads the code, runs the real tests, and shows you every step."
)

if not api_key:
    st.error(
        "The model service is not configured: no `GEMINI_API_KEY` was found in the app's "
        "secrets or environment, so requests can't be answered. (App owner: add the key in "
        "your hosting platform's secrets settings.)"
    )

for i, past_run in enumerate(st.session_state.runs):
    render_run(i, past_run)

if not st.session_state.runs:
    st.markdown("**Try one of these:**")
    columns = st.columns(len(EXAMPLE_REQUESTS))
    for column, example in zip(columns, EXAMPLE_REQUESTS):
        if column.button(example, width="stretch", disabled=not api_key):
            st.session_state.pending_request = example
            st.rerun()

typed = st.chat_input(
    f"Ask {BUDDY_NAME} about calculator or task_counter…",
    disabled=not api_key,
)
request = typed or st.session_state.pending_request
st.session_state.pending_request = None

if request:
    with st.chat_message("user"):
        st.markdown(request)
        st.caption(f"Case: {CASE_LABELS[case_choice]}")

    with st.chat_message("assistant", avatar="🐍"):
        status = st.status(f"{BUDDY_NAME} is working…", expanded=True)

        def show_live(step: TraceStep) -> None:
            with status:
                render_step(step)

        try:
            completer = make_gemini_completer(api_key, config)
            result = run_agent(request, completer, config, case_choice, on_step=show_live)
            outcome = result.status, result.answer, result.trace, result.model_calls, result.tool_calls
        except ModelServiceError as exc:
            outcome = "error", f"Model service problem: {exc}", [], 0, 0
        except Exception as exc:  # never show a raw stack trace to the user
            outcome = "error", f"Unexpected problem: {exc.__class__.__name__}. Please try again.", [], 0, 0

        run = dict(
            request=request,
            case=case_choice,
            status=outcome[0],
            answer=outcome[1],
            trace=outcome[2],
            model_calls=outcome[3],
            tool_calls=outcome[4],
            model=config.model,
            time=datetime.now().strftime("%H:%M:%S"),
        )
        labels = {"answered": "Done", "limit_reached": "Stopped at the limit", "error": "Could not finish"}
        status.update(
            label=f"{labels[run['status']]}: {len(run['trace'])} step(s)",
            state="error" if run["status"] == "error" else "complete",
            expanded=False,
        )
        render_answer(run)

    st.session_state.runs.append(run)
    st.rerun()
