"""Safe symbolic/numeric helper. It evaluates expressions, not arbitrary Python."""
import sympy as sp

def calculate(expression: str) -> str:
    allowed = set("0123456789.+-*/() ^eE ")
    if not expression or any(ch not in allowed for ch in expression):
        raise ValueError("Only arithmetic expressions using numbers and + - * / ^ parentheses are allowed.")
    expr = sp.sympify(expression.replace("^", "**"), evaluate=True)
    return f"{sp.sstr(expr)} = {sp.N(expr, 10)}"
