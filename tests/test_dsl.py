import pytest
from framelang import parse_task
from framelang.errors import DSLParseError, SpecValidationError

SOURCE = r'''# comments are ignored
task_contract "unit-test" {
  driver = "json"
  objective = "extract facts"
  request = "read input and return JSON"
  invariants = ["json", "json_schema"]
  output {
    format = "json"
    schema = {type: "object", required: ["name"], properties: {name: {type: "string"}}, additionalProperties: false}
    begin_marker = "<<<FL_OUT_BEGIN>>>"
    end_marker = "<<<FL_OUT_END>>>"
  }
  budget { max_attempts = 2; max_output_tokens = 80; max_total_output_tokens = 120; max_wall_seconds = 10 }
  generation { temperature = 0; top_p = 1; seed = 42 }
  retry { include_previous_output = true; include_failure_feedback = true }
}'''

def test_parse_nested_task_contract():
    task = parse_task(SOURCE)
    assert task.name == "unit-test"
    assert task.driver == "json"
    assert task.budget.max_attempts == 2
    assert task.output.schema["required"] == ["name"]
    assert task.generation.seed == 42

def test_parse_triple_quoted_prompt():
    task = parse_task('task "triple" { request = """line one\nline two""" }')
    assert "line one" in task.prompt and "line two" in task.prompt

def test_task_header_name_and_field_must_match():
    with pytest.raises(SpecValidationError, match="disagree"):
        parse_task('task "a" { name = "b"; request = "hello" }')

def test_duplicate_key_rejected():
    with pytest.raises(DSLParseError, match="duplicate key"):
        parse_task('task "x" { request = "a"; request = "b" }')

def test_unknown_fields_rejected():
    with pytest.raises(SpecValidationError, match="unknown top-level"):
        parse_task('task "x" { request = "a"; python_code = "evil" }')

def test_invalid_marker_pair_rejected():
    with pytest.raises(SpecValidationError, match="set together"):
        parse_task('task "x" { request = "a"; output { begin_marker = "A" } }')

def test_invalid_budget_rejected():
    with pytest.raises(SpecValidationError, match="between 1 and 8"):
        parse_task('task "x" { request = "a"; budget { max_attempts = 9 } }')

def test_empty_source_rejected():
    with pytest.raises(DSLParseError):
        parse_task("")


def test_wall_time_budget_is_parsed_from_the_correct_field():
    task = parse_task('task "x" { request = "go"; budget { max_wall_seconds = 7.5 } }')
    assert task.budget.max_wall_seconds == 7.5

def test_non_finite_generation_setting_is_rejected():
    with pytest.raises(SpecValidationError, match="finite"):
        parse_task('task "x" { request = "go"; generation { temperature = 1e999 } }')

def test_source_size_limit_is_enforced():
    with pytest.raises(DSLParseError, match="1 MiB"):
        parse_task(' ' * (1024 * 1024 + 1))


def test_task_spec_rejects_unsupported_output_format():
    with pytest.raises(SpecValidationError, match="output.format"):
        parse_task('task "x" {request = "do"; output {format = "yaml"}}')
