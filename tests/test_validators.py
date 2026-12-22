from framelang import parse_task
from framelang.validators import JSONSchemaValidator, ReadOnlySQLValidator, ValidatorRegistry

def task(schema):
    return parse_task('task "schema" { request = "return"; output {format = "json"; schema = ' + schema + '} }')

def test_schema_required_type_and_extra_properties():
    t = task('{type: "object", required: ["x"], properties: {x: {type: "integer"}}, additionalProperties: false}')
    report = JSONSchemaValidator().validate('{"x": true, "y": 1}', t)
    assert not report.ok
    codes = {x.code for x in report.issues}
    assert "schema_type" in codes and "schema_additional_property" in codes

def test_schema_nested_array():
    t = task('{type: "object", properties: {items: {type: "array", minItems: 1, items: {type: "number", minimum: 0}}}}')
    assert JSONSchemaValidator().validate('{"items":[1,2.5]}', t).ok
    assert not JSONSchemaValidator().validate('{"items":[]}', t).ok

def test_schema_unsupported_keyword_fails_closed():
    t = task('{type: "string", pattern: "^ok"}')
    report = JSONSchemaValidator().validate('"okay"', t)
    assert not report.ok and report.issues[0].code == "unsupported_schema_keyword"

def test_read_only_sql_accepts_select():
    t = parse_task('task "sql" {request = "select"; output {format = "sql"}}')
    assert ReadOnlySQLValidator().validate("SELECT * FROM t;", t).ok

def test_read_only_sql_rejects_mutation_and_multi_statement():
    t = parse_task('task "sql" {request = "select"; output {format = "sql"}}')
    assert not ReadOnlySQLValidator().validate("DELETE FROM t", t).ok
    assert not ReadOnlySQLValidator().validate("SELECT 1; SELECT 2", t).ok

def test_registry_includes_format_defaults():
    t = parse_task('task "py" {request = "code"; output {format = "python"}}')
    assert "python_syntax" in ValidatorRegistry().names_for(t)


def test_json_validator_rejects_duplicate_keys_and_non_standard_numbers():
    from framelang.validators import JSONValidator
    t = parse_task('task "j" { request = "json"; output {format = "json"} }')
    assert not JSONValidator().validate('{"x":1,"x":2}', t).ok
    assert not JSONValidator().validate('{"x":NaN}', t).ok
    assert not JSONValidator().validate('{"x":1e999}', t).ok

def test_schema_rejects_invalid_bound_type():
    t = task('{type: "array", minItems: 1.5}')
    report = JSONSchemaValidator().validate('[]', t)
    assert not report.ok
    assert "invalid_schema" in {issue.code for issue in report.issues}

def test_registry_catches_bad_custom_validator_implementation():
    from framelang.validators import ValidatorRegistry
    class Broken:
        name = "broken"
        def validate(self, output, task):
            raise RuntimeError("oracle crashed")
    registry = ValidatorRegistry([Broken()])
    t = parse_task('task "x" {request = "go"; invariants = ["broken"]}')
    report = registry.validate("candidate", t)
    assert not report.ok and report.issues[0].code == "validator_exception"


def test_read_only_sql_accepts_leading_line_comment():
    t = parse_task('task "sql" {request = "select"; output {format = "sql"}}')
    assert ReadOnlySQLValidator().validate('-- safe query\nSELECT 1', t).ok


def test_custom_validator_report_must_be_well_formed():
    import pytest
    from framelang.validators import ValidationReport, ValidationIssue
    with pytest.raises(TypeError, match="issues must be a tuple"):
        ValidationReport(False, [ValidationIssue("bad", "bad")])


def test_sql_rejects_repeated_trailing_semicolons():
    task = parse_task('task "sql" { request = "read only"; output { format = "sql" } }')
    report = ReadOnlySQLValidator().validate("SELECT 1;;", task)
    assert not report.ok
    assert "sql_multiple_statements" in {issue.code for issue in report.issues}


def test_sql_accepts_one_trailing_semicolon_and_semicolon_in_string():
    task = parse_task('task "sql" { request = "read only"; output { format = "sql" } }')
    validator = ReadOnlySQLValidator()
    assert validator.validate("SELECT ';' AS marker;", task).ok
    assert validator.validate("SELECT 1;", task).ok
