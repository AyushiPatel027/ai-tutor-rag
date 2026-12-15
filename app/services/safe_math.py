"""Safe arithmetic/equation solver for the tutor's solve_math tool.

The problem string is influenced by the student (via the model), so it is untrusted input.
This module never calls eval/exec/sympify/parse_expr. The text is parsed with Python's `ast`
module, every node type is checked against a whitelist, and the tree is converted to a sympy
expression by hand. On top of that it bounds the size of every intermediate value and the
exponents allowed, so a short input like 9**9**9**9 cannot hang or exhaust memory.

Supported: numbers, the variable x, + - * / ^ ** ( ), implicit multiplication such as 2x or
3(x+1), the constants pi and e, and the functions sqrt, abs, ln (natural log) and log (base 10).
Trigonometry is deliberately left out: degrees vs radians would give silently wrong answers.
"""
import ast
import re

import sympy

MAX_LENGTH = 200
MAX_NODES = 100
MAX_NUMBER = 10**15  # largest literal accepted
MAX_BITS = 100_000  # largest integer/rational (in bits) any intermediate result may reach
MAX_NUMERIC_EXPONENT = 100
MAX_POLY_DEGREE = 6  # exponent allowed on an expression containing x
MAX_SOLUTIONS = 10

X = sympy.Symbol("x", real=True)  # real, so abs(x) equations are solvable
_NAMES = {"x": X, "pi": sympy.pi, "e": sympy.E}
_FUNCS = {
    "sqrt": sympy.sqrt,
    "abs": sympy.Abs,
    "ln": sympy.log,
    "log": lambda v: sympy.log(v, 10),
}
_ALLOWED_CHARS = re.compile(r"^[0-9a-z+\-*/^().=\s×÷]+$")


class MathInputError(ValueError):
    """The input is not a supported arithmetic expression or equation."""


def _normalize(text: str) -> str:
    s = text.strip().lower().replace("×", "*").replace("÷", "/").replace("^", "**")
    s = re.sub(r"(?<![a-z0-9.])(\d+(?:\.\d+)?)\s*(?=[x(]|pi\b|e\b|sqrt|abs|ln|log)", r"\1*", s)
    s = re.sub(r"\)\s*(?=[\dx(]|pi\b|e\b|sqrt|abs|ln|log)", ")*", s)
    s = re.sub(r"\bx\s*(?=\()", "x*", s)
    return s


def _check_size(value: sympy.Expr) -> sympy.Expr:
    if value.is_Rational:
        p, q = int(value.p), int(value.q)
        if max(abs(p).bit_length(), q.bit_length()) > MAX_BITS:
            raise MathInputError("The numbers involved are too large")
    return value


class _Converter:
    def __init__(self) -> None:
        self.nodes = 0

    def convert(self, node: ast.AST) -> sympy.Expr:
        self.nodes += 1
        if self.nodes > MAX_NODES:
            raise MathInputError("The expression is too long")

        if isinstance(node, ast.Expression):
            return self.convert(node.body)

        if isinstance(node, ast.Constant):
            value = node.value
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise MathInputError("Only numbers are allowed")
            if abs(value) > MAX_NUMBER:
                raise MathInputError("A number in the expression is too large")
            return sympy.Rational(str(value)) if isinstance(value, float) else sympy.Integer(value)

        if isinstance(node, ast.Name):
            if node.id not in _NAMES:
                raise MathInputError(f"Unknown name '{node.id}'. Only x, pi and e are allowed")
            return _NAMES[node.id]

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            operand = self.convert(node.operand)
            return -operand if isinstance(node.op, ast.USub) else operand

        if isinstance(node, ast.BinOp):
            left, right = self.convert(node.left), self.convert(node.right)
            if isinstance(node.op, ast.Add):
                return _check_size(left + right)
            if isinstance(node.op, ast.Sub):
                return _check_size(left - right)
            if isinstance(node.op, ast.Mult):
                return _check_size(left * right)
            if isinstance(node.op, ast.Div):
                if right == 0:
                    raise MathInputError("Division by zero is undefined")
                return _check_size(left / right)
            if isinstance(node.op, ast.Pow):
                return self._pow(left, right)
            raise MathInputError("Operator not supported")

        if isinstance(node, ast.Call):
            if (
                not isinstance(node.func, ast.Name)
                or node.func.id not in _FUNCS
                or len(node.args) != 1
                or node.keywords
            ):
                raise MathInputError("Function not supported. Use sqrt, abs, ln or log")
            arg = self.convert(node.args[0])
            if node.func.id in ("ln", "log") and arg.is_number and arg <= 0:
                raise MathInputError("Logarithm is only defined for positive numbers")
            if node.func.id == "sqrt" and arg.is_number and arg < 0:
                raise MathInputError("Square root of a negative number is not supported")
            return _check_size(_FUNCS[node.func.id](arg))

        raise MathInputError("Unsupported expression")

    @staticmethod
    def _pow(base: sympy.Expr, exponent: sympy.Expr) -> sympy.Expr:
        if exponent.free_symbols:
            raise MathInputError("The exponent must be a number")
        if not exponent.is_number or not exponent.is_real:
            raise MathInputError("The exponent must be a real number")
        if base.free_symbols:
            if not (exponent.is_Integer and 0 <= exponent <= MAX_POLY_DEGREE):
                raise MathInputError(f"Powers of x must be whole numbers from 0 to {MAX_POLY_DEGREE}")
        elif abs(exponent) > MAX_NUMERIC_EXPONENT:
            raise MathInputError(f"Exponents above {MAX_NUMERIC_EXPONENT} are not supported")
        if base == 0 and exponent <= 0:
            raise MathInputError("Zero to a non-positive power is undefined")
        if base.is_number and base < 0 and not exponent.is_Integer:
            raise MathInputError("A negative number to a fractional power is not supported")
        return _check_size(base**exponent)


def _parse(text: str) -> sympy.Expr:
    if not text.strip():
        raise MathInputError("Empty expression")
    try:
        tree = ast.parse(_normalize(text), mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        raise MathInputError("Could not read the expression") from exc
    return _Converter().convert(tree)


def solve(problem: str) -> dict:
    """Evaluates an expression or solves an equation in x. Never raises: returns
    {"ok": False, "error": ...} for anything unsupported, so the model can explain it."""
    try:
        if not isinstance(problem, str):
            raise MathInputError("The problem must be text")
        if len(problem) > MAX_LENGTH:
            raise MathInputError(f"The expression is longer than {MAX_LENGTH} characters")
        if not _ALLOWED_CHARS.match(problem.lower()):
            raise MathInputError("The expression contains characters that are not allowed")

        if problem.count("=") > 1:
            raise MathInputError("Only one '=' is allowed")
        if "=" in problem:
            left_text, right_text = problem.split("=", 1)
            left, right = _parse(left_text), _parse(right_text)
            if X not in (left - right).free_symbols:
                raise MathInputError("An equation needs the variable x")
            solutions = sympy.solve(sympy.Eq(left, right), X)
            return {"ok": True, "solutions": [str(s) for s in solutions[:MAX_SOLUTIONS]]}

        value = _parse(problem)
        if value.free_symbols:
            return {"ok": True, "result": str(sympy.simplify(value))}
        if value.has(sympy.zoo, sympy.nan, sympy.oo, -sympy.oo):
            raise MathInputError("The result is undefined")
        return {"ok": True, "result": str(sympy.simplify(value)), "decimal": str(sympy.N(value, 15))}
    except MathInputError as exc:
        return {"ok": False, "error": str(exc)}
    except (RecursionError, MemoryError, ArithmeticError):
        return {"ok": False, "error": "The expression is too complex"}
    except (NotImplementedError, ValueError, TypeError):
        return {"ok": False, "error": "Could not solve this one"}
