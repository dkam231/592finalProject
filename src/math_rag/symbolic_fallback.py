"""Solve a bounded subset of model-transcribed problems without executing model code."""
import ast
from contextlib import contextmanager
import keyword
import signal

import sympy as sp


PROMPT = """Translate the problem into an exact system of polynomial equations only if
solving that system uniquely determines the requested result. Preserve all constraints
in the problem. Return a JSON object, with no prose or markdown. Use one to three variables
and the same domain for each. Supported domains are real, positive, nonnegative, integer,
positive_integer, nonnegative_integer, and complex. Both sides of each equation must be
combined into an expression equal to zero. Expressions may use +, -, *, division by a
constant, and ^ with a literal exponent from 0 to 4. Use explicit multiplication. Use
fractions for exact rational constants. The target must be an expression in the variables
and the given constants. Do not encode a guessed answer as a constant or as a constraint.
If this representation would omit a requirement, return {}.
Example: {"variables":["x","y"],"domain":"positive","equations":["x+y-10","x*y-21"],
"target":"x^2+y^2"}

PROBLEM
"""

DOMAINS = {
    "real": ("is_real",),
    "positive": ("is_positive",),
    "nonnegative": ("is_nonnegative",),
    "integer": ("is_integer",),
    "positive_integer": ("is_integer", "is_positive"),
    "nonnegative_integer": ("is_integer", "is_nonnegative"),
    "complex": ("is_complex",),
}


def polynomial(text, symbols):
    """Convert only a small arithmetic expression into a rational polynomial."""
    if not isinstance(text, str) or len(text) > 160:
        raise ValueError("invalid expression")
    tree = ast.parse(text.replace("^", "**").strip(), mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 70:
        raise ValueError("expression too large")

    def checked(poly):
        if (poly.total_degree() > 4 or len(poly.terms()) > 20
                or any(abs(num) > 10**30 or den > 10**30
                       for num, den in (c.as_numer_denom() for c in poly.coeffs()))):
            raise ValueError("polynomial too large")
        return poly

    def convert(node):
        if isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) <= 10**9:
            return sp.Poly(node.value, *symbols.values(), domain=sp.QQ)
        if isinstance(node, ast.Name) and node.id in symbols:
            return sp.Poly(symbols[node.id], *symbols.values(), domain=sp.QQ)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = convert(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp):
            left, right = convert(node.left), convert(node.right)
            if isinstance(node.op, ast.Add):
                return checked(left + right)
            if isinstance(node.op, ast.Sub):
                return checked(left - right)
            if isinstance(node.op, ast.Mult):
                return checked(left * right)
            if isinstance(node.op, ast.Div) and right.total_degree() == 0 and not right.is_zero:
                return checked(left.mul_ground(1 / right.LC()))
            if isinstance(node.op, ast.Pow) and isinstance(node.right, ast.Constant):
                exponent = node.right.value
                if type(exponent) is int and 0 <= exponent <= 4 and left.total_degree() * exponent <= 4:
                    return checked(left ** exponent)
        raise ValueError("unsupported expression")

    return convert(tree.body)


@contextmanager
def solve_timeout():
    def expire(_signum, _frame):
        raise TimeoutError

    handler = signal.signal(signal.SIGALRM, expire)
    signal.alarm(3)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, handler)


def solve_transcription(spec):
    """Return one exact target shared by all admissible solutions, or abstain."""
    if not isinstance(spec, dict):
        return None
    names, equations, domain = (spec.get(key) for key in ("variables", "equations", "domain"))
    if (not isinstance(names, list) or not 1 <= len(names) <= 3
            or not all(isinstance(n, str) and n.isascii() and n.isalpha()
                       and len(n) <= 8 and not keyword.iskeyword(n) for n in names)
            or len(names) != len(set(names)) or not isinstance(equations, list)
            or not 1 <= len(equations) <= 4 or not isinstance(domain, str) or domain not in DOMAINS):
        return None
    symbols = {name: sp.Symbol(name) for name in names}
    try:
        with solve_timeout():
            polys = [polynomial(text, symbols) for text in equations]
            target = polynomial(spec.get("target"), symbols).as_expr()
            if not target.free_symbols:
                return None
            if len(names) == 3 and any(poly.total_degree() > 1 for poly in polys):
                return None
            coefficients = [poly.as_expr() for poly in polys]
            solutions = sp.solve(coefficients, list(symbols.values()), dict=True)
            targets = set()
            for solution in solutions:
                if set(solution) != set(symbols.values()):
                    return None
                if any(value.free_symbols for value in solution.values()):
                    return None
                checks = [getattr(value, flag) for value in solution.values() for flag in DOMAINS[domain]]
                if False in checks:
                    continue
                if None in checks or any(sp.simplify(eq.subs(solution)) != 0 for eq in coefficients):
                    return None
                targets.add(sp.simplify(target.subs(solution)))
            if len(targets) == 1:
                return sp.latex(targets.pop())
    except (ValueError, SyntaxError, TimeoutError, NotImplementedError, sp.PolynomialError,
            sp.CoercionFailed):
        return None
    return None
