import ast
import json
import operator
from urllib.parse import quote

import requests

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent too large")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


def calculate(expression: str) -> str:
    """Safely evaluate a basic arithmetic expression using AST."""
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _eval_node(tree)
        if isinstance(result, float) and result.is_integer():
            result = int(result)
        return json.dumps({"expression": expression, "result": result})
    except ZeroDivisionError:
        return json.dumps({"error": "Division by zero"})
    except Exception as exc:
        return json.dumps({"error": f"Invalid expression: {exc}"})


def wiki_summary(topic: str) -> str:
    """Fetch a short summary for a topic from the Wikipedia REST API."""
    cleaned = topic.strip().replace(" ", "_")
    if not cleaned:
        return json.dumps({"error": "Topic cannot be empty"})

    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{quote(cleaned, safe='')}"
    headers = {"User-Agent": "ai-tool-agent/1.0 (Educational Internship Project)"}
    try:
        resp = requests.get(url, headers=headers, timeout=8)
        if resp.status_code == 404:
            return json.dumps({"error": f"No Wikipedia article found for '{topic}'"})
        resp.raise_for_status()
        data = resp.json()
        return json.dumps({
            "title": data.get("title", topic),
            "summary": data.get("extract", ""),
            "url": data.get("content_urls", {}).get("desktop", {}).get("page", ""),
        })
    except requests.RequestException as exc:
        return json.dumps({"error": f"Wikipedia request failed: {exc}"})


def format_json_note(title: str, bullets: list[str]) -> str:
    """Return a clean, structured JSON note."""
    note = {
        "title": title.strip(),
        "bullets": [str(item).strip() for item in bullets if str(item).strip()],
    }
    return json.dumps(note, indent=2)


TOOL_REGISTRY = {
    "calculate": calculate,
    "wiki_summary": wiki_summary,
    "format_json_note": format_json_note,
}

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Safely evaluate an arithmetic expression such as '12 * (4 + 3) / 2'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Arithmetic expression using numbers and +, -, *, /, //, %, **.",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "wiki_summary",
            "description": "Fetch a short summary of a topic from Wikipedia.",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": "Topic or article title to look up on Wikipedia.",
                    }
                },
                "required": ["topic"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "format_json_note",
            "description": "Format a title and list of bullet points into a structured JSON note.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "Title of the note.",
                    },
                    "bullets": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of key bullet points.",
                    },
                },
                "required": ["title", "bullets"],
            },
        },
    },
]
