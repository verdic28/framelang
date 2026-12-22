"""Heuristic static checks; explicitly NOT a sandbox or a security boundary."""
from __future__ import annotations
import ast
import re
from dataclasses import dataclass

@dataclass(frozen=True)
class SecurityFinding:
    code: str
    message: str

@dataclass(frozen=True)
class SecurityReport:
    allowed: bool
    findings: tuple[SecurityFinding, ...]

_PATTERNS = (
    ("shell_execution", re.compile(r"\b(?:os\.system|subprocess\.(?:run|Popen|call|check_output)|system)\s*\(", re.I), "possible shell/process execution"),
    ("destructive_command", re.compile(r"(?:\brm\s+-rf\b|\bmkfs\b|\bdd\s+if=\S+|\bformat\s+c:)", re.I), "possible destructive system command"),
    ("network_exfiltration", re.compile(r"\b(?:curl\s+https?://|urllib\.request\.urlopen|requests\.(?:get|post))", re.I), "possible outbound network access"),
    ("sql_destructive", re.compile(r"\b(?:DROP\s+TABLE|TRUNCATE\s+TABLE|DELETE\s+FROM)\b", re.I), "possible destructive SQL statement"),
    ("prompt_override", re.compile(r"\bignore\s+(?:all\s+)?previous\s+instructions\b", re.I), "prompt-injection-like instruction text"),
)
_UNSAFE_IMPORTS = {"os", "subprocess", "socket", "shutil", "ctypes", "requests", "httpx", "pathlib", "importlib", "urllib", "http", "ftplib", "smtplib", "pickle", "marshal", "builtins"}
_UNSAFE_CALLS = {"eval", "exec", "compile", "__import__"}
_UNSAFE_ATTRIBUTES = {"__subclasses__", "__builtins__", "__globals__", "eval", "exec", "compile", "__import__"}

def scan_text(text: str, domain: str = "text") -> SecurityReport:
    """Return heuristic findings for suspicious text/code.

    A clean result is not proof of safety. Never run untrusted model-generated code
    in the application process; use a separately hardened OS/container sandbox.
    """
    findings: list[SecurityFinding] = []
    for code, pattern, message in _PATTERNS:
        if pattern.search(text): findings.append(SecurityFinding(code, message))
    if domain.lower() in {"python", "py"}:
        try:
            tree = ast.parse(text)
        except SyntaxError:
            tree = None
        if tree is not None:
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root = alias.name.split(".")[0]
                        if root in _UNSAFE_IMPORTS: findings.append(SecurityFinding("unsafe_import", f"import of {root!r} requires review"))
                elif isinstance(node, ast.ImportFrom):
                    root = (node.module or "").split(".")[0]
                    if root in _UNSAFE_IMPORTS:
                        findings.append(SecurityFinding("unsafe_import", f"import from {root!r} requires review"))
                    if root == "builtins":
                        for alias in node.names:
                            if alias.name in _UNSAFE_CALLS:
                                findings.append(SecurityFinding("dynamic_execution", f"import of builtins.{alias.name} requires review"))
                elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _UNSAFE_CALLS:
                    findings.append(SecurityFinding("dynamic_execution", f"call to {node.func.id}() requires review"))
                elif isinstance(node, ast.Attribute) and node.attr in _UNSAFE_ATTRIBUTES:
                    findings.append(SecurityFinding("dunder_escape", f"attribute {node.attr!r} requires review"))
    # Stable de-duplication prevents repeating the same AST finding for duplicate imports.
    unique = {(f.code, f.message): f for f in findings}
    ordered = tuple(unique.values())
    return SecurityReport(not ordered, ordered)
