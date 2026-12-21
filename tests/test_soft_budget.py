import pytest
from framelang.adapters import SoftThinkBudget


class FakeTokenizer:
    unk_token_id = -1
    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return {"<think>": [1, 2], "</think>": [3, 4]}[text]


class FakeScores:
    def __init__(self, vocab_size=8):
        self.values = [float(i) for i in range(vocab_size)]
        self.shape = (1, vocab_size)
    def clone(self):
        other = FakeScores(len(self.values))
        other.values = list(self.values)
        return other
    def fill_(self, value):
        self.values = [value] * len(self.values)
        return self
    def __setitem__(self, key, value):
        rows, column = key
        if rows != slice(None):
            raise AssertionError("test double only supports full batch row assignment")
        self.values[column] = value


def test_soft_budget_is_noop_until_open_marker_appears():
    processor = SoftThinkBudget(FakeTokenizer(), prompt_length=2, max_think_tokens=2)
    scores = FakeScores()
    result = processor([[99, 98, 7, 7, 7]], scores)
    assert result is scores
    assert not processor.forced and not processor.closed


def test_soft_budget_forces_multi_token_close_marker_in_order():
    processor = SoftThinkBudget(FakeTokenizer(), prompt_length=2, max_think_tokens=2)
    first = processor([[99, 98, 1, 2, 7, 6]], FakeScores())
    assert processor.forced
    assert first.values[3] == 0.0
    assert all(value == float("-inf") for i, value in enumerate(first.values) if i != 3)

    second = processor([[99, 98, 1, 2, 7, 6, 3]], FakeScores())
    assert second.values[4] == 0.0

    final_scores = FakeScores()
    third = processor([[99, 98, 1, 2, 7, 6, 3, 4]], final_scores)
    assert third is final_scores
    assert processor.closed


def test_soft_budget_does_not_force_when_trace_closed_naturally():
    processor = SoftThinkBudget(FakeTokenizer(), prompt_length=1, max_think_tokens=1)
    scores = FakeScores()
    result = processor([[90, 1, 2, 8, 3, 4]], scores)
    assert result is scores
    assert processor.closed and not processor.forced


def test_soft_budget_completes_a_partially_generated_close_marker():
    processor = SoftThinkBudget(FakeTokenizer(), prompt_length=1, max_think_tokens=2)
    result = processor([[90, 1, 2, 8, 8, 3]], FakeScores())
    assert result.values[4] == 0.0
    assert processor.forced


def test_soft_budget_rejects_multi_row_batch():
    processor = SoftThinkBudget(FakeTokenizer(), prompt_length=1, max_think_tokens=1)
    with pytest.raises(ValueError, match="batch size"):
        processor([[90, 1, 2], [91, 1, 2]], FakeScores())


def test_soft_budget_rejects_unknown_marker_tokens():
    class UnknownTokenizer(FakeTokenizer):
        unk_token_id = 9
        def encode(self, text, add_special_tokens=False):
            return [9] if text == "<think>" else [3, 4]
    with pytest.raises(ValueError, match="unknown token"):
        SoftThinkBudget(UnknownTokenizer(), prompt_length=1)
