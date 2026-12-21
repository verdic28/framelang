from framelang.cli import main

def test_cli_validate(tmp_path, capsys):
    f = tmp_path / "task.fl"
    f.write_text('task "cli" { request = "say hello" }')
    assert main(["validate", str(f)]) == 0
    assert '"valid": true' in capsys.readouterr().out

def test_cli_ledger_verify(tmp_path, capsys):
    f = tmp_path / "empty.jsonl"
    f.write_text("")
    assert main(["ledger", "verify", str(f)]) == 0
