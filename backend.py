# backend.py
import os
import sqlite3
import time
import requests
import ast
import operator as op
from bs4 import BeautifulSoup
from datetime import datetime
from typing import List, Dict, Optional, Any

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage


# -------------------------
# LLM (OpenRouter/OpenAI)
# -------------------------
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
OPENROUTER_BASE = os.getenv("OPENROUTER_BASE", "https://openrouter.ai/api/v1")

llm = ChatOpenAI(
    model="openai/gpt-4o-mini",
    api_key=OPENROUTER_API_KEY,
    base_url=OPENROUTER_BASE,
    temperature=0.15,
)

# -------------------------
# Simple sqlite storage
# -------------------------
DB_PATH = "chatbot.db"
_conn = sqlite3.connect(DB_PATH, check_same_thread=False)
_cur = _conn.cursor()
_cur.execute(
    """
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id TEXT,
    role TEXT,
    content TEXT,
    created_at REAL
)
"""
)
_conn.commit()


def _save_message(thread_id: str, role: str, content: str):
    try:
        _cur.execute(
            "INSERT INTO messages (thread_id, role, content, created_at) VALUES (?, ?, ?, ?)",
            (thread_id, role, content, time.time()),
        )
        _conn.commit()
    except Exception:
        pass


def _load_messages(thread_id: str) -> List[BaseMessage]:
    _cur.execute(
        "SELECT role, content FROM messages WHERE thread_id = ? ORDER BY id ASC", (thread_id,)
    )
    rows = _cur.fetchall()
    out = []
    for role, content in rows:
        if role == "user":
            out.append(HumanMessage(content=content))
        else:
            out.append(AIMessage(content=content))
    return out


def retrieve_all_threads() -> List[str]:
    _cur.execute("SELECT DISTINCT thread_id FROM messages")
    rows = _cur.fetchall()
    return [r[0] for r in rows if r and r[0]]


# -------------------------
# Tools
# -------------------------

def smart_web_search(query: str) -> str:
    """
    Quick DuckDuckGo HTML snippet (short). We do not show raw HTML in UI;
    this is passed to the LLM as background context only.
    """
    try:
        r = requests.get(f"https://duckduckgo.com/html/?q={query}", timeout=6)
        return r.text[:4000]
    except Exception as e:
        return f"Error(web): {e}"


def get_stock_price(symbol: str) -> dict:
    """
    Query Alpha Vantage for a quick Global Quote.
    Returns a small dict with fallback handling.
    """
    try:
        key = "C9PE94QUEW9VWGFM"  # demo key used earlier; replace if you have your own
        url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey={key}"
        r = requests.get(url, timeout=6)
        try:
            j = r.json()
        except Exception:
            return {"symbol": symbol, "error": "Invalid JSON from provider", "raw": r.text[:400]}
        quote = j.get("Global Quote") or j.get("Global_Quote") or {}
        price = quote.get("05. price") or quote.get("05. Price")
        if price:
            return {"symbol": symbol, "price": price, "source": "AlphaVantage"}
        # fallback message
        return {"symbol": symbol, "note": "Live price temporarily unavailable", "source": "AlphaVantage"}
    except Exception as e:
        return {"symbol": symbol, "error": str(e)}


def live_website_reader(url: str) -> str:
    """
    Read and clean text from a given URL (first ~3000 chars).
    """
    try:
        html = requests.get(url, timeout=8).text
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "aside", "form"]):
            tag.decompose()
        text = " ".join(soup.stripped_strings)
        return text[:3000]
    except Exception as e:
        return f"Error(site): {e}"


def get_current_datetime() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# -------------------------
# Calculator: safe eval using ast
# -------------------------
# allowed operators
ALLOWED_OPERATORS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.Pow: op.pow,
    ast.USub: op.neg,
    ast.UAdd: op.pos,
    ast.Mod: op.mod,
    ast.FloorDiv: op.floordiv,
}


def _safe_eval(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Num):  # type: ignore[attr-defined]
        return node.n
    if hasattr(ast, "Constant") and isinstance(node, ast.Constant):  # py3.8+
        return node.value
    if isinstance(node, ast.BinOp):
        left = _safe_eval(node.left)
        right = _safe_eval(node.right)
        op_type = type(node.op)
        if op_type in ALLOWED_OPERATORS:
            return ALLOWED_OPERATORS[op_type](left, right)
        raise ValueError(f"Operator {op_type} not allowed")
    if isinstance(node, ast.UnaryOp):
        operand = _safe_eval(node.operand)
        op_type = type(node.op)
        if op_type in ALLOWED_OPERATORS:
            return ALLOWED_OPERATORS[op_type](operand)
        raise ValueError(f"Unary operator {op_type} not allowed")
    raise ValueError(f"Unsupported expression: {node}")


def calculate_expression(expr: str) -> dict:
    """
    Safely evaluate a simple arithmetic expression and return result or error.
    """
    try:
        # sanitize common tokens
        expr = expr.replace("×", "*").replace("x", "*").replace("^", "**")
        # parse AST in eval mode
        node = ast.parse(expr, mode="eval")
        val = _safe_eval(node)
        return {"expression": expr, "result": val}
    except Exception as e:
        return {"expression": expr, "error": str(e)}


# -------------------------
# run_tools_silently: execute only requested tools
# -------------------------
def run_tools_silently(query: str, tools: Optional[List[str]] = None) -> Dict[str, object]:
    """
    Run only requested tools and return dict of outputs.
    keys: "web", "stock", "site", "time", "calculator"
    """
    tools = tools or []
    out: Dict[str, object] = {}

    if "web" in tools:
        out["web"] = smart_web_search(query)

    if "stock" in tools:
        # naive ticker extraction (AAPL if none found)
        ticker = "AAPL"
        words = query.upper().replace(",", " ").split()
        for w in words:
            if w.isalpha() and 1 <= len(w) <= 5:
                if w.lower() in {"what", "the", "is", "price", "of", "stock"}:
                    continue
                ticker = w
                break
        out["stock"] = get_stock_price(ticker)

    if "site" in tools:
        # try to extract a URL or fallback to entity homepage heuristics
        url = None
        for tok in query.split():
            if tok.startswith("http") or "www." in tok:
                url = tok
                break
        if not url:
            # simple fallback: if query mentions a brand like apple, try apple.com
            lowered = query.lower()
            if "apple" in lowered:
                url = "https://www.apple.com"
            elif "google" in lowered:
                url = "https://www.google.com"
            elif "openai" in lowered:
                url = "https://openai.com"
            else:
                url = ""
        if url:
            out["site"] = live_website_reader(url)
        else:
            out["site"] = "No site detected."

    if "time" in tools:
        out["time"] = get_current_datetime()

    if "calculator" in tools:
        # detect expression from query (naive: everything after keywords)
        expr = query
        # if user typed like "calculate 5+7" remove leading words
        for kw in ("calculate", "compute", "what is", "what's", "evaluate", "=", "answer"):
            if kw in expr.lower():
                expr = expr.lower().split(kw, 1)[-1].strip()
        out["calculator"] = calculate_expression(expr)

    return out


# -------------------------
# Minimal chatbot shim
# -------------------------
class Chatbot:
    def stream(self, request, config=None, stream_mode="messages"):
        """
        Accept {'messages': [HumanMessage(...)]} and yield (AIMessage, metadata).
        """
        config = config or {}
        thread_id = config.get("configurable", {}).get("thread_id", "default")
        messages = request.get("messages", [])
        for m in messages:
            if isinstance(m, HumanMessage):
                _save_message(thread_id, "user", m.content)

        last = messages[-1].content if messages else ""
        try:
            ai = llm.invoke([HumanMessage(content=last)])
            content = ai.content if hasattr(ai, "content") else str(ai)
        except Exception as e:
            content = f"LLM error: {e}"

        _save_message(thread_id, "assistant", content)
        yield AIMessage(content=content), {"finished": True}

    def get_state(self, config):
        thread_id = config.get("configurable", {}).get("thread_id", "default")
        msgs = _load_messages(thread_id)

        class StateObj:
            def __init__(self, values):
                self.values = values

        return StateObj({"messages": msgs})


chatbot = Chatbot()
