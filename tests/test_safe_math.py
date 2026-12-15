import json
import time

import pytest
import sympy

from app.services import agent_tools, safe_math
from app.services.safe_math import solve


@pytest.mark.parametrize(
    "problem,result",
    [
        ("2+3", "5"),
        ("12*7+5", "89"),
        ("2*(3+4)/7", "2"),
        ("2^3", "8"),
        ("2**10", "1024"),
        ("10/4", "5/2"),
        ("-3+5", "2"),
        ("7÷2", "7/2"),
        ("3×4", "12"),
        ("sqrt(16)", "4"),
        ("abs(-7)", "7"),
        ("log(1000)", "3"),
        ("0.5+0.25", "3/4"),
        ("2(3+4)", "14"),
        ("(1+2)(3+4)", "21"),
    ],
)
def test_expressions(problem, result):
    out = solve(problem)
    assert out["ok"] is True, out
    assert out["result"] == result


def test_decimal_is_returned_for_numeric_results():
    assert solve("1/3")["decimal"].startswith("0.33333333")


@pytest.mark.parametrize(
    "problem,solutions",
    [
        ("2*x+3=11", ["4"]),
        ("2x+3=11", ["4"]),
        ("x^2=9", ["-3", "3"]),
        ("3(x+1)=12", ["3"]),
        ("x/2=5", ["10"]),
        ("abs(x)=4", ["-4", "4"]),
    ],
)
def test_equations(problem, solutions):
    out = solve(problem)
    assert out["ok"] is True, out
    assert sorted(out["solutions"]) == sorted(solutions)


@pytest.mark.parametrize(
    "hostile",
    [
        "__import__('os').system('echo pwned')",
        "__import__('os')",
        "().__class__.__bases__[0].__subclasses__()",
        "[].__class__",
        "open('secrets.txt').read()",
        "exec('1')",
        "eval('1')",
        "lambda: 1",
        "x if x else x",
        "x and x",
        "not x",
        "'a'*3",
        "x.real",
        "x[0]",
        "sympy.Symbol('a')",
        "1; import os",
        "a+b",
        "y+1",
        "x2",
        "2j",
        "True+1",
        "globals()",
        "chr(65)",
        "print(1)",
        "sin(1)",
        "factorial(5)",
        "1 if 1 else 2",
        "{}",
        "...",
        "x=1=2",
        "",
        "   ",
        "=",
        "2+",
        "((((((",
    ],
)
def test_hostile_or_unsupported_input_is_rejected(hostile):
    out = solve(hostile)
    assert out["ok"] is False
    assert "error" in out


def test_never_uses_eval_style_parsing(monkeypatch):
    """Proves the fix: sympify/parse_expr/eval/exec are not reachable from solve()."""

    def boom(*a, **k):
        raise AssertionError("unsafe parser used")

    monkeypatch.setattr(sympy, "sympify", boom)
    monkeypatch.setattr(sympy.parsing.sympy_parser, "parse_expr", boom)
    monkeypatch.setattr("builtins.eval", boom)
    monkeypatch.setattr("builtins.exec", boom)
    assert solve("2*x+3=11")["solutions"] == ["4"]
    assert solve("2+2")["result"] == "4"


@pytest.mark.parametrize(
    "bomb",
    [
        "9**9**9**9",
        "9^9^9^9",
        "10**1000000",
        "(2**100)**100**100",
        "((2**100)**100)**100",
        "99999999999999**100**100",
        "x**1000",
        "x**x",
        "2**x",
        "1e400",
        "9" * 200,
        "(" * 100 + "1" + ")" * 100,
        "+".join(["1"] * 150),
        "x**6**6",
    ],
)
def test_resource_bombs_return_quickly(bomb):
    start = time.monotonic()
    out = solve(bomb)
    assert time.monotonic() - start < 2.0
    assert out["ok"] is False or bomb == "(" * 100 + "1" + ")" * 100


def test_length_limit():
    assert solve("1+" * 150 + "1")["ok"] is False


@pytest.mark.parametrize("bad", ["1/0", "0**0", "0**-1", "(-8)**(1/3)", "ln(0)", "log(-1)", "sqrt(-4)", "x=x", "5=5"])
def test_undefined_math_is_an_error_not_a_crash(bad):
    out = solve(bad)
    assert out["ok"] is False and out["error"]


def test_non_string_input():
    for bad in (None, 5, ["1+1"], {"a": 1}):
        assert solve(bad)["ok"] is False


def test_errors_do_not_leak_internals():
    out = solve("__import__('os')")
    assert "Traceback" not in out["error"] and "File" not in out["error"]


# --- the agent tool wrapper -------------------------------------------------------------


def test_solve_math_tool_uses_safe_solver():
    assert agent_tools.solve_math("2*x+3=11") == {"ok": True, "solutions": ["4"]}
    assert agent_tools.solve_math("__import__('os')")["ok"] is False


async def _dispatch(name, args):
    return await agent_tools.dispatch_tool_call(name, args, None, "school", "std", None, "english")


async def test_dispatch_solve_math():
    text, cites = await _dispatch("solve_math", json.dumps({"problem": "6*7"}))
    assert json.loads(text)["result"] == "42" and cites is None


@pytest.mark.parametrize(
    "name,args",
    [
        ("solve_math", "{not json"),
        ("solve_math", "[1, 2]"),
        ("solve_math", "{}"),
        ("solve_math", '{"problem": 5}'),
        ("solve_math", '{"problem": null}'),
        ("search_textbook", "{}"),
        ("search_textbook", '{"query": ""}'),
        ("search_textbook", '{"query": 7}'),
        ("search_textbook", "garbage"),
        ("no_such_tool", "{}"),
    ],
)
async def test_dispatch_survives_malformed_model_arguments(name, args):
    text, cites = await _dispatch(name, args)
    assert isinstance(text, str) and text
    assert cites is None


async def test_search_query_is_truncated(monkeypatch):
    seen = {}

    async def fake_search(db, school_id, standard_id, subject_id, medium, query):
        seen["query"] = query
        return []

    monkeypatch.setattr(agent_tools, "search_textbook", fake_search)
    text, _ = await _dispatch("search_textbook", json.dumps({"query": "q" * 5000}))
    assert len(seen["query"]) == 500
    assert "No matching" in text
