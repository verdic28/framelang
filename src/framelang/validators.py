"""Deterministic output validators and a deliberately small JSON Schema subset."""
from __future__ import annotations
import ast
import json
import math
import re
import sqlite3
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol
from .models import TaskSpec
from .security import scan_text

@dataclass(frozen=True)
class ValidationIssue:
    code: str
    message: str

    def __post_init__(self) -> None:
        if not isinstance(self.code, str) or not self.code.strip() or not isinstance(self.message, str):
            raise ValueError("validation issues require a non-empty string code and string message")

@dataclass(frozen=True)
class ValidationReport:
    ok: bool
    issues: tuple[ValidationIssue, ...] = ()
    details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.ok, bool):
            raise TypeError("validation report ok must be boolean")
        if not isinstance(self.issues, tuple) or any(not isinstance(x, ValidationIssue) for x in self.issues):
            raise TypeError("validation report issues must be a tuple of ValidationIssue values")
        if not isinstance(self.details, Mapping):
            raise TypeError("validation report details must be a mapping")

class Validator(Protocol):
    name: str
    def validate(self, output: str, task: TaskSpec) -> ValidationReport: ...

class FunctionValidator:
    """Wrap a custom deterministic property oracle supplied by the application."""
    def __init__(self, name: str, function: Callable[[str, TaskSpec], bool | str | ValidationReport]):
        self.name = name
        self.function = function
    def validate(self, output: str, task: TaskSpec) -> ValidationReport:
        try:
            result = self.function(output, task)
        except Exception as exc:
            return ValidationReport(False, (ValidationIssue("oracle_exception", f"{type(exc).__name__}: {exc}"),))
        if isinstance(result, ValidationReport):
            return result
        if isinstance(result, str):
            return ValidationReport(result == "", () if result == "" else (ValidationIssue("oracle_failed", result),))
        if isinstance(result, bool):
            return ValidationReport(result, () if result else (ValidationIssue("oracle_failed", f"{self.name} rejected the output"),))
        return ValidationReport(False, (ValidationIssue("oracle_invalid_result", "custom validator must return bool, str or ValidationReport"),))

class NonEmptyValidator:
    name = "non_empty"
    def validate(self, output: str, task: TaskSpec) -> ValidationReport:
        ok = bool(output.strip())
        return ValidationReport(ok, () if ok else (ValidationIssue("empty_output", "output is empty"),))

class JSONValidator:
    name = "json"
    def validate(self, output: str, task: TaskSpec) -> ValidationReport:
        try:
            value = _strict_json_loads(output)
        except (json.JSONDecodeError, ValueError) as exc:
            return ValidationReport(False, (ValidationIssue("invalid_json", str(exc)[:240]),))
        return ValidationReport(True, details={"json_type": type(value).__name__})

class JSONSchemaValidator:
    name = "json_schema"
    SUPPORTED = {"type", "enum", "const", "required", "properties", "items", "minItems", "maxItems", "minLength", "maxLength", "minimum", "maximum", "additionalProperties"}

    def validate(self, output: str, task: TaskSpec) -> ValidationReport:
        if task.output.schema is None:
            return ValidationReport(False, (ValidationIssue("missing_schema", "json_schema validator requires output.schema"),))
        try:
            value = _strict_json_loads(output)
        except (json.JSONDecodeError, ValueError) as exc:
            return ValidationReport(False, (ValidationIssue("invalid_json", str(exc)[:240]),))
        issues: list[ValidationIssue] = []
        try:
            self._check(value, task.output.schema, "$", issues)
        except RecursionError:
            issues.append(ValidationIssue("schema_nesting_too_deep", "JSON/schema nesting exceeds the validator recursion limit"))
        return ValidationReport(not issues, tuple(issues), {"schema_subset": "framelang-v1"})

    def _check(self, value: Any, schema: Mapping[str, Any], path: str, issues: list[ValidationIssue]) -> None:
        if not isinstance(schema, Mapping):
            issues.append(ValidationIssue("invalid_schema", f"schema at {path} must be an object")); return
        unsupported = sorted(set(schema) - self.SUPPORTED)
        if unsupported:
            issues.append(ValidationIssue("unsupported_schema_keyword", f"unsupported JSON Schema keyword(s) at {path}: {', '.join(unsupported)}")); return
        expected = schema.get("type")
        if expected is not None:
            types = {"object": dict, "array": list, "string": str, "integer": int, "number": (int, float), "boolean": bool, "null": type(None)}
            if not isinstance(expected, str) or expected not in types:
                issues.append(ValidationIssue("unsupported_schema_type", f"unsupported type {expected!r} at {path}")); return
            actual = isinstance(value, types[expected]) and not (expected in ("integer", "number") and isinstance(value, bool))
            if not actual:
                issues.append(ValidationIssue("schema_type", f"{path} must be {expected}")); return
        if "enum" in schema:
            if not isinstance(schema["enum"], list):
                issues.append(ValidationIssue("invalid_schema", f"enum at {path} must be an array"))
            elif not any(_json_equal(value, candidate) for candidate in schema["enum"]):
                issues.append(ValidationIssue("schema_enum", f"{path} is not one of the permitted enum values"))
        if "const" in schema and not _json_equal(value, schema["const"]):
            issues.append(ValidationIssue("schema_const", f"{path} does not equal the required constant"))
        if isinstance(value, dict):
            required = schema.get("required", [])
            if not isinstance(required, list) or any(not isinstance(x, str) for x in required):
                issues.append(ValidationIssue("invalid_schema", f"required at {path} must be an array of strings")); return
            for key in required:
                if key not in value:
                    issues.append(ValidationIssue("schema_required", f"{path}.{key} is required"))
            props = schema.get("properties", {})
            if not isinstance(props, Mapping):
                issues.append(ValidationIssue("invalid_schema", f"properties at {path} must be an object")); return
            for key, child_schema in props.items():
                if key in value:
                    self._check(value[key], child_schema, f"{path}.{key}", issues)
            additional = schema.get("additionalProperties", True)
            if additional is False:
                for key in value.keys() - props.keys():
                    issues.append(ValidationIssue("schema_additional_property", f"{path}.{key} is not allowed"))
            elif isinstance(additional, Mapping):
                for key in value.keys() - props.keys():
                    self._check(value[key], additional, f"{path}.{key}", issues)
            elif not isinstance(additional, bool):
                issues.append(ValidationIssue("invalid_schema", f"additionalProperties at {path} must be bool or object"))
        if isinstance(value, list):
            if _valid_bound(schema, "minItems", path, issues, integer=True) is not None and len(value) < schema["minItems"]:
                issues.append(ValidationIssue("schema_min_items", f"{path} has fewer than minItems"))
            if _valid_bound(schema, "maxItems", path, issues, integer=True) is not None and len(value) > schema["maxItems"]:
                issues.append(ValidationIssue("schema_max_items", f"{path} has more than maxItems"))
            items = schema.get("items")
            if items is not None:
                for i, child in enumerate(value): self._check(child, items, f"{path}[{i}]", issues)
        if isinstance(value, str):
            if _valid_bound(schema, "minLength", path, issues, integer=True) is not None and len(value) < schema["minLength"]:
                issues.append(ValidationIssue("schema_min_length", f"{path} is shorter than minLength"))
            if _valid_bound(schema, "maxLength", path, issues, integer=True) is not None and len(value) > schema["maxLength"]:
                issues.append(ValidationIssue("schema_max_length", f"{path} is longer than maxLength"))
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            minimum = _valid_bound(schema, "minimum", path, issues, integer=False)
            maximum = _valid_bound(schema, "maximum", path, issues, integer=False)
            if minimum is not None and value < minimum: issues.append(ValidationIssue("schema_minimum", f"{path} is below minimum"))
            if maximum is not None and value > maximum: issues.append(ValidationIssue("schema_maximum", f"{path} is above maximum"))

class PythonSyntaxValidator:
    name = "python_syntax"
    def validate(self, output: str, task: TaskSpec) -> ValidationReport:
        try:
            ast.parse(output)
            return ValidationReport(True, details={"check": "syntax_only"})
        except SyntaxError as exc:
            return ValidationReport(False, (ValidationIssue("python_syntax", f"{exc.msg} at line {exc.lineno}, column {exc.offset}"),))

class ReadOnlySQLValidator:
    """Conservative SQL text guard; not a dialect parser or execution sandbox."""
    name = "sql_read_only"
    _blocked = re.compile(
        r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|VACUUM|PRAGMA|"
        r"REINDEX|ANALYZE|TRUNCATE|MERGE|COPY|GRANT|REVOKE|LOAD_EXTENSION|INSTALL|UNINSTALL|"
        r"CALL|EXEC|EXECUTE|DO)\b", re.I
    )
    _dangerous_functions = re.compile(
        r"\b(LOAD_EXTENSION|PG_READ_FILE|PG_LS_DIR|LO_IMPORT|LO_EXPORT|WRITEFILE|READFILE|XP_CMDSHELL)\s*\(",
        re.I,
    )

    def validate(self, output: str, task: TaskSpec) -> ValidationReport:
        sql = output.strip()
        if not sql:
            return ValidationReport(False, (ValidationIssue("empty_sql", "SQL query is empty"),))
        scrubbed, issue = _scrub_sql_literals_and_comments(sql)
        if issue:
            return ValidationReport(False, (ValidationIssue("sql_lexical_error", issue),))
        if not re.match(r"^(SELECT|WITH)\b", scrubbed.lstrip(), re.I):
            return ValidationReport(False, (ValidationIssue("sql_not_read_only", "only SELECT or WITH queries are allowed"),))
        if self._blocked.search(scrubbed):
            return ValidationReport(False, (ValidationIssue("sql_mutation_keyword", "query contains a write/administrative SQL keyword"),))
        if self._dangerous_functions.search(scrubbed):
            return ValidationReport(False, (ValidationIssue("sql_unsafe_function", "query calls a filesystem/process/network-capable SQL function"),))
        if re.search(r"\bINTO\b", scrubbed, re.I):
            return ValidationReport(False, (ValidationIssue("sql_select_into", "SELECT INTO can create or write objects and is not allowed"),))
        # Permit exactly one terminal semicolon, with only whitespace after it.
        statement = scrubbed.rstrip()
        if ";" in statement:
            if not statement.endswith(";") or statement.count(";") != 1:
                return ValidationReport(False, (ValidationIssue("sql_multiple_statements", "multiple statements or misplaced semicolons are not allowed"),))
        return ValidationReport(True, details={"check": "static_read_only_policy", "warning": "heuristic_only"})


def _scrub_sql_literals_and_comments(sql: str) -> tuple[str, str | None]:
    """Replace quoted values/comments with spaces while preserving SQL structure.

    Supports common ANSI quoting plus MySQL backticks and bracket identifiers.
    Executable MySQL comments are rejected explicitly. This is defense-in-depth,
    not a complete SQL lexer for every dialect.
    """
    out: list[str] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""
        if sql.startswith("/*!", i):
            return "", "executable MySQL comments are not allowed"
        if ch == "-" and nxt == "-":
            i += 2
            while i < n and sql[i] != "\n":
                i += 1
            out.append("\n")
            i += 1 if i < n else 0
            continue
        if ch == "#":  # MySQL line comment
            i += 1
            while i < n and sql[i] != "\n":
                i += 1
            out.append("\n")
            i += 1 if i < n else 0
            continue
        if ch == "/" and nxt == "*":
            end = sql.find("*/", i + 2)
            if end < 0:
                return "", "unclosed SQL block comment"
            segment = sql[i:end + 2]
            out.append("".join("\n" if c == "\n" else " " for c in segment))
            i = end + 2
            continue
        if ch in ("'", '"', "`", "["):
            closing = "]" if ch == "[" else ch
            i += 1
            while i < n:
                if sql[i] == closing:
                    if closing != "]" and i + 1 < n and sql[i + 1] == closing:
                        i += 2
                        continue
                    i += 1
                    break
                # FrameLang's read-only scanner follows ANSI SQL quote rules:
                # backslash is not an escape for a quote. Treating \\' as an
                # escaped quote is unsafe for PostgreSQL's default
                # standard_conforming_strings mode and for SQLite. Dialects
                # which enable backslash escapes need a dialect-aware parser;
                # this conservative guard must not silently assume that mode.
                i += 1
            else:
                return "", "unclosed SQL quoted value or identifier"
            out.append(" ")
            continue
        out.append(ch)
        i += 1
    return "".join(out), None

class StaticSecurityValidator:
    name = "security_static"
    def validate(self, output: str, task: TaskSpec) -> ValidationReport:
        report = scan_text(output, task.output.format)
        issues = tuple(ValidationIssue(x.code, x.message) for x in report.findings)
        return ValidationReport(report.allowed, issues, {"scanner": "heuristic_static_v1"})

class ValidatorRegistry:
    def __init__(self, validators: list[Validator] | None = None):
        self._validators: dict[str, Validator] = {}
        defaults: list[Validator] = [NonEmptyValidator(), JSONValidator(), JSONSchemaValidator(), PythonSyntaxValidator(), ReadOnlySQLValidator(), StaticSecurityValidator()]
        for validator in defaults:
            self.register(validator)
        # User-supplied validators extend defaults; matching names intentionally replace them.
        for validator in validators or []:
            self.register(validator)

    def register(self, validator: Validator) -> None:
        name = getattr(validator, "name", None)
        if not isinstance(name, str) or not name.strip():
            raise ValueError("validator must define a non-empty string name")
        if not callable(getattr(validator, "validate", None)):
            raise TypeError("validator must implement validate(output, task)")
        self._validators[name] = validator

    def get(self, name: str) -> Validator | None:
        return self._validators.get(name)

    def names_for(self, task: TaskSpec) -> tuple[str, ...]:
        names = ["non_empty"]
        if task.output.format == "json": names.append("json")
        if task.output.format == "python": names.append("python_syntax")
        if task.output.format == "sql": names.append("sql_read_only")
        if task.output.schema is not None: names.append("json_schema")
        names.extend(task.output.validators)
        names.extend(task.invariants)
        # Stable de-duplication retains declared order.
        return tuple(dict.fromkeys(names))

    def validate(self, output: str, task: TaskSpec) -> ValidationReport:
        all_issues: list[ValidationIssue] = []
        details: dict[str, Any] = {}
        for name in self.names_for(task):
            validator = self.get(name)
            if validator is None:
                all_issues.append(ValidationIssue("unknown_validator", f"validator {name!r} is not registered"))
                continue
            try:
                report = validator.validate(output, task)
                if not isinstance(report, ValidationReport):
                    raise TypeError("validator must return ValidationReport")
            except Exception as exc:
                all_issues.append(ValidationIssue("validator_exception", f"{name}: {type(exc).__name__}: {exc}"[:300]))
                continue
            all_issues.extend(report.issues)
            details[name] = dict(report.details)
        return ValidationReport(not all_issues, tuple(all_issues), details)


def _strict_json_loads(source: str) -> Any:
    """Parse standard JSON, rejecting duplicate keys and non-finite numbers."""
    def reject_constant(value: str):
        raise ValueError(f"non-standard numeric constant {value!r} is not valid JSON")

    def parse_float(value: str) -> float:
        parsed = float(value)
        if not math.isfinite(parsed):
            raise ValueError(f"non-finite number {value!r} is not valid JSON")
        return parsed

    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON object key {key!r}")
            result[key] = value
        return result

    _check_json_nesting(source, max_depth=256)
    try:
        return json.loads(source, parse_constant=reject_constant, parse_float=parse_float, object_pairs_hook=unique_object)
    except RecursionError as exc:
        raise ValueError("JSON nesting exceeds the parser recursion limit") from exc


def _check_json_nesting(source: str, max_depth: int = 256) -> None:
    """Bound JSON container depth before parsing to avoid recursion/stack abuse."""
    depth = 0
    in_string = False
    escaped = False
    for char in source:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in "[{":
            depth += 1
            if depth > max_depth:
                raise ValueError(f"JSON nesting exceeds the maximum supported depth of {max_depth}")
        elif char in "]}":
            depth = max(0, depth - 1)


def _json_equal(left: Any, right: Any) -> bool:
    """JSON equality that does not conflate booleans with numeric 0/1."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if type(left) is not type(right):
        return False
    if isinstance(left, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    return left == right


def _valid_bound(schema: Mapping[str, Any], key: str, path: str, issues: list[ValidationIssue], integer: bool):
    if key not in schema:
        return None
    value = schema[key]
    valid = isinstance(value, int) and not isinstance(value, bool) if integer else isinstance(value, (int, float)) and not isinstance(value, bool)
    if not valid or (not integer and not math.isfinite(value)):
        issues.append(ValidationIssue("invalid_schema", f"{key} at {path} must be {'a finite integer' if integer else 'a finite number'}"))
        return None
    if value < 0 and key in {"minItems", "maxItems", "minLength", "maxLength"}:
        issues.append(ValidationIssue("invalid_schema", f"{key} at {path} cannot be negative"))
        return None
    return value
