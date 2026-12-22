"""FrameLang v1 task-contract parser.

The grammar is deliberately small and dependency-free. It accepts task/task_contract
blocks, nested objects, arrays, strings (including triple-quoted strings), numbers,
booleans and null. It is a configuration language, not an arbitrary-code evaluator.
"""
from __future__ import annotations
import ast
import json
import math
import re
from dataclasses import dataclass
from typing import Any
from .errors import DSLParseError, SpecValidationError
from .models import BudgetSpec, GenerationSpec, OutputSpec, RetrySpec, TaskSpec

# Keep the recursive-descent parser comfortably below Python's interpreter
# recursion limit.  This is a language-level constraint, not a Python setting.
MAX_PARSE_DEPTH = 64
MAX_INTEGER_DIGITS = 1000

@dataclass(frozen=True)
class Token:
    kind: str
    value: str
    line: int
    column: int

class Lexer:
    _number = re.compile(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?")
    _ident = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]*")

    def __init__(self, source: str):
        if not isinstance(source, str):
            raise TypeError("FrameLang source must be a string")
        if len(source.encode("utf-8")) > 1024 * 1024:
            raise DSLParseError("FrameLang source exceeds the 1 MiB parser limit")
        self.source = source
        self.i = 0
        self.line = 1
        self.col = 1
        self.tokens: list[Token] = []

    def _advance(self, text: str) -> None:
        parts = text.split("\n")
        if len(parts) > 1:
            self.line += len(parts) - 1
            self.col = len(parts[-1]) + 1
        else:
            self.col += len(text)
        self.i += len(text)

    def tokenize(self) -> list[Token]:
        s = self.source
        while self.i < len(s):
            ch = s[self.i]
            if ch.isspace():
                self._advance(ch)
                continue
            if s.startswith("#", self.i) or s.startswith("//", self.i):
                end = s.find("\n", self.i)
                self._advance(s[self.i:] if end < 0 else s[self.i:end])
                continue
            line, col = self.line, self.col
            if s.startswith('"""', self.i) or s.startswith("'''", self.i):
                quote = s[self.i:self.i+3]
                end = self.i + 3
                while end < len(s) and not s.startswith(quote, end):
                    if s[end] == "\\":
                        end += 2
                    else:
                        end += 1
                if end >= len(s):
                    raise DSLParseError(f"unterminated triple-quoted string at {line}:{col}")
                raw = s[self.i+3:end]
                self.tokens.append(Token("TRIPLE", raw, line, col))
                self._advance(s[self.i:end+3])
                continue
            if ch in ('"', "'"):
                quote = ch
                end = self.i + 1
                escaped = False
                while end < len(s):
                    c = s[end]
                    if escaped:
                        escaped = False
                    elif c == "\\":
                        escaped = True
                    elif c == quote:
                        break
                    end += 1
                if end >= len(s):
                    raise DSLParseError(f"unterminated string at {line}:{col}")
                raw = s[self.i:end+1]
                self.tokens.append(Token("STRING", raw, line, col))
                self._advance(raw)
                continue
            if ch in "{}[]=,:;":
                self.tokens.append(Token(ch, ch, line, col))
                self._advance(ch)
                continue
            number = self._number.match(s, self.i)
            if number:
                raw = number.group(0)
                self.tokens.append(Token("NUMBER", raw, line, col))
                self._advance(raw)
                continue
            ident = self._ident.match(s, self.i)
            if ident:
                raw = ident.group(0)
                self.tokens.append(Token("IDENT", raw, line, col))
                self._advance(raw)
                continue
            raise DSLParseError(f"unexpected character {ch!r} at {line}:{col}")
        self.tokens.append(Token("EOF", "", self.line, self.col))
        return self.tokens

class Parser:
    def __init__(self, tokens: list[Token]):
        self.tokens = tokens
        self.i = 0
        self.depth = 0

    def _enter_container(self, token: Token) -> None:
        self.depth += 1
        if self.depth > MAX_PARSE_DEPTH:
            self.depth -= 1
            raise DSLParseError(
                f"maximum nesting depth of {MAX_PARSE_DEPTH} exceeded at {token.line}:{token.column}"
            )

    def _leave_container(self) -> None:
        self.depth -= 1

    @property
    def current(self) -> Token:
        return self.tokens[self.i]

    def take(self, kind: str | None = None) -> Token:
        tok = self.current
        if kind and tok.kind != kind:
            raise DSLParseError(f"expected {kind!r}, got {tok.value or tok.kind!r} at {tok.line}:{tok.column}")
        self.i += 1
        return tok

    def parse(self) -> tuple[str | None, dict[str, Any]]:
        if self.current.kind != "IDENT" or self.current.value not in ("task", "task_contract"):
            t = self.current
            raise DSLParseError(f"source must start with 'task' or 'task_contract' at {t.line}:{t.column}")
        self.take("IDENT")
        name = None
        if self.current.kind == "STRING":
            name = self.parse_string(self.take("STRING"))
        block = self.parse_block()
        if self.current.kind != "EOF":
            t = self.current
            raise DSLParseError(f"unexpected trailing token {t.value!r} at {t.line}:{t.column}")
        return name, block

    def parse_block(self) -> dict[str, Any]:
        opening = self.current
        self._enter_container(opening)
        try:
            self.take("{")
            out: dict[str, Any] = {}
            while self.current.kind != "}":
                if self.current.kind == "EOF":
                    t = self.current
                    raise DSLParseError(f"unclosed block starting before {t.line}:{t.column}")
                key_token = self.current
                key = self.take("IDENT").value
                if key in out:
                    raise DSLParseError(f"duplicate key {key!r} near {key_token.line}:{key_token.column}")
                if self.current.kind == "{":
                    out[key] = self.parse_block()
                else:
                    self.take("=")
                    out[key] = self.parse_value()
                if self.current.kind in (";", ","):
                    self.take()
            self.take("}")
            return out
        finally:
            self._leave_container()

    def parse_value(self) -> Any:
        tok = self.current
        if tok.kind in ("STRING", "TRIPLE"):
            return self.parse_string(self.take())
        if tok.kind == "NUMBER":
            raw = self.take("NUMBER").value
            if any(c in raw for c in ".eE"):
                value = float(raw)
                if not math.isfinite(value):
                    raise SpecValidationError(f"non-finite numeric literal at {tok.line}:{tok.column}")
                return value
            digits = raw.lstrip("-")
            if len(digits) > MAX_INTEGER_DIGITS:
                raise DSLParseError(
                    f"integer literal exceeds {MAX_INTEGER_DIGITS} digits at {tok.line}:{tok.column}"
                )
            try:
                return int(raw)
            except ValueError as exc:
                raise DSLParseError(f"invalid integer literal at {tok.line}:{tok.column}: {exc}") from exc
        if tok.kind == "IDENT":
            raw = self.take("IDENT").value
            return {"true": True, "false": False, "null": None}.get(raw, raw)
        if tok.kind == "[":
            self._enter_container(tok)
            try:
                self.take("[")
                values = []
                while self.current.kind != "]":
                    if self.current.kind == "EOF":
                        raise DSLParseError(f"unclosed array at {tok.line}:{tok.column}")
                    values.append(self.parse_value())
                    if self.current.kind in (",", ";"):
                        self.take()
                    elif self.current.kind != "]":
                        t = self.current
                        raise DSLParseError(f"expected ',' or ']' at {t.line}:{t.column}")
                self.take("]")
                return values
            finally:
                self._leave_container()
        if tok.kind == "{":
            self._enter_container(tok)
            try:
                self.take("{")
                obj: dict[str, Any] = {}
                while self.current.kind != "}":
                    keytok = self.current
                    key = self.parse_string(self.take("STRING")) if keytok.kind == "STRING" else self.take("IDENT").value
                    if key in obj:
                        raise DSLParseError(f"duplicate object key {key!r} at {keytok.line}:{keytok.column}")
                    self.take(":")
                    obj[key] = self.parse_value()
                    if self.current.kind in (",", ";"):
                        self.take()
                    elif self.current.kind != "}":
                        t = self.current
                        raise DSLParseError(f"expected ',' or '}}' at {t.line}:{t.column}")
                self.take("}")
                return obj
            finally:
                self._leave_container()
        raise DSLParseError(f"expected a value, got {tok.value or tok.kind!r} at {tok.line}:{tok.column}")

    @staticmethod
    def parse_string(tok: Token) -> str:
        raw = tok.value
        if tok.kind == "TRIPLE":
            return raw
        try:
            return json.loads(raw) if raw.startswith('"') else ast.literal_eval(raw)
        except (ValueError, SyntaxError, json.JSONDecodeError) as exc:
            raise DSLParseError(f"invalid string at {tok.line}:{tok.column}: {exc}") from exc


def parse_task(source: str) -> TaskSpec:
    """Parse a FrameLang task source string into a validated immutable TaskSpec."""
    name_from_header, raw = Parser(Lexer(source).tokenize()).parse()
    allowed = {"version", "name", "driver", "request", "prompt", "objective", "system", "invariants", "output", "budget", "generation", "retry", "metadata", "max_attempts", "max_output_tokens"}
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise SpecValidationError(f"unknown top-level field(s): {', '.join(unknown)}")
    name = raw.get("name", name_from_header or "unnamed-task")
    prompt = raw.get("prompt", raw.get("request", ""))
    out_raw = _mapping(raw.get("output", {}), "output")
    budget_raw = _mapping(raw.get("budget", {}), "budget")
    gen_raw = _mapping(raw.get("generation", {}), "generation")
    retry_raw = _mapping(raw.get("retry", {}), "retry")
    _check_keys(out_raw, {"format", "schema", "validators", "begin_marker", "end_marker"}, "output")
    _check_keys(budget_raw, {"max_attempts", "max_output_tokens", "max_total_output_tokens", "max_wall_seconds", "max_feedback_chars"}, "budget")
    _check_keys(gen_raw, {"temperature", "top_p", "seed", "stop", "native_options"}, "generation")
    _check_keys(retry_raw, {"include_previous_output", "include_failure_feedback"}, "retry")
    conflicting_budget_keys = {"max_attempts", "max_output_tokens"}.intersection(raw).intersection(budget_raw)
    if conflicting_budget_keys:
        names = ", ".join(sorted(conflicting_budget_keys))
        raise DSLParseError(f"conflicting top-level and budget declarations for: {names}")
    try:
        budget = BudgetSpec(
            max_attempts=raw.get("max_attempts", budget_raw.get("max_attempts", 3)),
            max_output_tokens=raw.get("max_output_tokens", budget_raw.get("max_output_tokens", 1200)),
            max_total_output_tokens=budget_raw.get("max_total_output_tokens", 3600),
            max_wall_seconds=budget_raw.get("max_wall_seconds", 120.0),
            max_feedback_chars=budget_raw.get("max_feedback_chars", 1200),
        )
        generation = GenerationSpec(
            temperature=gen_raw.get("temperature", 0.0),
            top_p=gen_raw.get("top_p", 1.0),
            seed=gen_raw.get("seed", 20261221),
            stop=tuple(_string_list(gen_raw.get("stop", []), "generation.stop")),
            native_options=_mapping(gen_raw.get("native_options", {}), "generation.native_options"),
        )
        output = OutputSpec(
            format=out_raw.get("format", "text"),
            schema=out_raw.get("schema"),
            validators=tuple(_string_list(out_raw.get("validators", []), "output.validators")),
            begin_marker=out_raw.get("begin_marker"),
            end_marker=out_raw.get("end_marker"),
        )
        retry = RetrySpec(
            include_previous_output=retry_raw.get("include_previous_output", True),
            include_failure_feedback=retry_raw.get("include_failure_feedback", True),
        )
        invariants = tuple(_string_list(raw.get("invariants", []), "invariants"))
        if output.schema is not None and not isinstance(output.schema, dict):
            raise SpecValidationError("output.schema must be an object")
        if output.format not in {"text", "json", "python", "sql", "cpp"}:
            raise SpecValidationError("output.format must be one of: text, json, python, sql, cpp")
        if not isinstance(retry.include_previous_output, bool) or not isinstance(retry.include_failure_feedback, bool):
            raise SpecValidationError("retry flags must be booleans")
        if not isinstance(name, str) or not isinstance(prompt, str):
            raise SpecValidationError("task name and request/prompt must be strings")
        if "name" in raw and name_from_header and raw["name"] != name_from_header:
            raise SpecValidationError("task header name and name field disagree")
        return TaskSpec(
            name=name, prompt=prompt,
            objective=raw.get("objective", "Produce the requested output and satisfy every declared invariant."),
            system=raw.get("system", ""), driver=raw.get("driver", "general"),
            invariants=invariants, output=output, budget=budget, generation=generation,
            retry=retry, version=str(raw.get("version", "1")),
            metadata=_mapping(raw.get("metadata", {}), "metadata"),
        )
    except (TypeError, ValueError) as exc:
        if isinstance(exc, SpecValidationError):
            raise
        raise SpecValidationError(str(exc)) from exc


def _mapping(value: Any, field: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise SpecValidationError(f"{field} must be a block/object")
    return value

def _string_list(value: Any, field: str) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(x, str) for x in value):
        raise SpecValidationError(f"{field} must be an array of strings")
    return value

def _check_keys(values: dict[str, Any], allowed: set[str], field: str) -> None:
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise SpecValidationError(f"unknown {field} field(s): {', '.join(unknown)}")
