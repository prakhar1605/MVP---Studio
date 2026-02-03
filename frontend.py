# frontend.py
import streamlit as st
import uuid
from typing import List

from langchain_core.messages import HumanMessage
from backend import chatbot, run_tools_silently

# ----------------- Helpers -----------------
def new_thread_id():
    return str(uuid.uuid4())


def detect_tools(user_text: str) -> List[str]:
    """
    Decide which tools are needed based on user query.
    Possible tools: stock, site, web, time, calculator
    """
    t = user_text.lower()
    tools = []

    # CALCULATOR triggers: explicit keywords or math symbols
    calc_keywords = ["calculate", "compute", "what is", "what's", "evaluate", "calc", "="]
    if any(k in t for k in calc_keywords) or any(s in user_text for s in ["+", "-", "*", "/", "^", "×", "÷"]):
        # but avoid false positives when user asks something like "what is the capital"
        # We will treat short expressions or presence of math characters as calculator
        # If it's clearly a general "what is" that is not math, calculator may be filtered later.
        # Quick heuristic: if there's a digit or operator, treat as calculator
        if any(ch.isdigit() for ch in user_text) or any(op in user_text for op in "+-*/^×÷="):
            tools.append("calculator")

    # STOCK triggers
    stock_keywords = ["stock price", "price of", "share price", "ticker", "stock", "aapl", "tsla", "nse", "bse"]
    if any(kw in t for kw in stock_keywords):
        tools.append("stock")

    # WEBSITE triggers
    site_keywords = ["summarize website", "summarize site", "read website", "read site", "website", "www.", "http"]
    if any(kw in t for kw in site_keywords):
        tools.append("site")

    # WEB SEARCH triggers
    web_keywords = ["search", "look up", "who is", "what is", "tell me about", "find information", "founder", "who founded"]
    if any(kw in t for kw in web_keywords):
        tools.append("web")

    # TIME triggers
    time_keywords = ["time", "date", "today", "now", "current time"]
    if any(k in t for k in time_keywords):
        tools.append("time")

    # dedupe preserve order
    final = []
    for x in tools:
        if x not in final:
            final.append(x)
    return final


# ----------------- Session init -----------------
if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = new_thread_id()
if "history" not in st.session_state:
    st.session_state["history"] = []

# ----------------- Sidebar -----------------
st.sidebar.title("ThinkStudio MVP")
if st.sidebar.button("New Chat"):
    st.session_state["thread_id"] = new_thread_id()
    st.session_state["history"] = []

st.sidebar.markdown("### Tip")
st.sidebar.write(
    "Normal chat works by default. Tools (stock / web / site / time / calculator) run only when needed and show progress."
)

# ----------------- Main UI -----------------
st.title("ThinkStudio MVP")
st.caption("Agentic demo: Tools run only when required")

# render history
for m in st.session_state["history"]:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

# user input
user_input = st.chat_input("Type your message")

if user_input:
    # show user message
    st.session_state["history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    tools_needed = detect_tools(user_input)

    # CASE A: no tools -> normal LLM chat
    if not tools_needed:
        with st.chat_message("assistant"):
            CONFIG = {"configurable": {"thread_id": st.session_state["thread_id"]}}
            collected = []
            for msg, _ in chatbot.stream({"messages": [HumanMessage(content=user_input)]}, config=CONFIG):
                collected.append(msg.content)
            final_answer = "\n\n".join(collected)
            st.markdown(final_answer)

        st.session_state["history"].append({"role": "assistant", "content": final_answer})

    # CASE B: tools required
    else:
        with st.chat_message("assistant"):
            status = st.status("🧠 Preparing requested tools...", expanded=True)

            # call the backend once with all requested tools to avoid duplicate calls
            # but we will update status per-tool for UI visibility
            # run_tools_silently accepts a list; we'll call it once per tool group for clear status updates
            tool_data = {}

            # Run tools in the preferred order and update the status label per tool so CEO sees each call
            if "calculator" in tools_needed:
                status.update(label="🧮 Running calculator", state="running")
                # run only calculator
                tool_data.update(run_tools_silently(user_input, tools=["calculator"]))

            if "web" in tools_needed:
                status.update(label="🔎 Running DuckDuckGo search", state="running")
                tool_data.update(run_tools_silently(user_input, tools=["web"]))

            if "stock" in tools_needed:
                status.update(label="📈 Fetching stock data", state="running")
                tool_data.update(run_tools_silently(user_input, tools=["stock"]))

            if "site" in tools_needed:
                status.update(label="🌐 Reading website content", state="running")
                tool_data.update(run_tools_silently(user_input, tools=["site"]))

            if "time" in tools_needed:
                status.update(label="🕒 Fetching current time", state="running")
                tool_data.update(run_tools_silently(user_input, tools=["time"]))

            # small pacing for nicer demo
            try:
                import time as _t
                _t.sleep(0.18)
            except Exception:
                pass

            # show quick note of which tools were invoked (visible to CEO)
            invoked = ", ".join(tools_needed)
            status.update(label=f"🔧 Tools invoked: {invoked} — synthesizing", state="running")

            # prepare hidden context for LLM (do not reveal raw HTML)
            hidden_parts = []
            if "calculator" in tool_data:
                # calculator result we can show in UI briefly too
                calc = tool_data.get("calculator", {})
                if "result" in calc:
                    # show calculator result before LLM synthesizes (makes it obvious)
                    st.markdown(f"**Calculator result:** `{calc['result']}`")
                hidden_parts.append(f"CALCULATOR_RESULT:\n{str(calc)[:500]}")

            if "web" in tool_data:
                hidden_parts.append(f"WEB_SNIPPET:\n{str(tool_data.get('web',''))[:2000]}")

            if "stock" in tool_data:
                hidden_parts.append(f"STOCK_DATA:\n{str(tool_data.get('stock',''))[:1000]}")

            if "site" in tool_data:
                hidden_parts.append(f"SITE_SNIPPET:\n{str(tool_data.get('site',''))[:2000]}")

            if "time" in tool_data:
                hidden_parts.append(f"CURRENT_TIME:\n{str(tool_data.get('time',''))}")

            combined_prompt = f"""
You are an executive assistant.

User question:
{user_input}

Background (hidden to user; for your context only):
{chr(10).join(hidden_parts)}

Answer concisely and confidently. If CURRENT_TIME is present, include the current time in the answer.
"""

            # ask LLM
            collected = []
            CONFIG = {"configurable": {"thread_id": st.session_state["thread_id"]}}
            for msg, _ in chatbot.stream({"messages": [HumanMessage(content=combined_prompt)]}, config=CONFIG):
                collected.append(msg.content)
            final_answer = "\n\n".join(collected)

            status.update(label="✅ Done", state="complete", expanded=False)
            st.markdown(final_answer)

        # save assistant result
        st.session_state["history"].append({"role": "assistant", "content": final_answer})
