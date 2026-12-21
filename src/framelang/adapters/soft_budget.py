"""Optional tokenizer-aware soft landing for marker-based reasoning traces.

This is a Hugging Face/Transformers logits-processor helper, not a universal LLM
control. It only acts when the generated sequence contains the configured opening
marker and counts tokens after that marker. It does not see or cap private reasoning
that a provider never exposes as generated text.
"""
from __future__ import annotations
from typing import Any


def _find_subsequence(sequence: list[int], pattern: list[int], start: int = 0) -> int:
    if not pattern or len(pattern) > len(sequence):
        return -1
    for index in range(start, len(sequence) - len(pattern) + 1):
        if sequence[index:index + len(pattern)] == pattern:
            return index
    return -1


def _longest_suffix_prefix(sequence: list[int], pattern: list[int]) -> int:
    """Length of the longest suffix of sequence that is a prefix of pattern."""
    for size in range(min(len(sequence), len(pattern) - 1), 0, -1):
        if sequence[-size:] == pattern[:size]:
            return size
    return 0


class SoftThinkBudget:
    """Force a clean close-marker after a bounded visible thinking trace.

    Create a fresh instance per generation call. It is stateful and currently
    supports batch size one, matching the single-prompt Transformers adapter.

    Example::

        adapter = TransformersAdapter(
            model,
            tokenizer,
            logits_processor_factory=lambda prompt_len: SoftThinkBudget(
                tokenizer, prompt_len, max_think_tokens=1050
            ),
        )

    The tokenizer must encode both markers. If the model does not emit the opening
    marker, this processor leaves its logits untouched and does not force anything.
    """

    def __init__(
        self,
        tokenizer: Any,
        prompt_length: int,
        max_think_tokens: int = 950,
        open_marker: str = "<think>",
        close_marker: str = "</think>",
    ) -> None:
        for label, value in (("prompt_length", prompt_length), ("max_think_tokens", max_think_tokens)):
            if isinstance(value, bool) or not isinstance(value, int) or value < (0 if label == "prompt_length" else 1):
                raise ValueError(f"{label} must be {'non-negative' if label == 'prompt_length' else 'positive'} integer")
        if not isinstance(open_marker, str) or not open_marker or not isinstance(close_marker, str) or not close_marker:
            raise ValueError("open_marker and close_marker must be non-empty strings")
        if open_marker == close_marker:
            raise ValueError("open_marker and close_marker must differ")
        self.prompt_length = prompt_length
        self.max_think_tokens = max_think_tokens
        self.open_marker = open_marker
        self.close_marker = close_marker
        try:
            self.open_ids = list(tokenizer.encode(open_marker, add_special_tokens=False))
            self.close_ids = list(tokenizer.encode(close_marker, add_special_tokens=False))
        except Exception as exc:
            raise ValueError(f"tokenizer could not encode thinking markers: {type(exc).__name__}: {exc}") from exc
        if not self.open_ids or not self.close_ids:
            raise ValueError("tokenizer returned an empty token sequence for a thinking marker")
        unknown_id = getattr(tokenizer, "unk_token_id", None)
        if unknown_id is not None and (unknown_id in self.open_ids or unknown_id in self.close_ids):
            raise ValueError("tokenizer maps a thinking marker to its unknown token; choose explicit supported markers")
        self.closed = False
        self.forced = False
        self._forcing = False
        self._force_start: int | None = None
        self._next_close_index = 0

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        if self.closed:
            return scores
        try:
            rows = input_ids.tolist() if callable(getattr(input_ids, "tolist", None)) else input_ids
            if not isinstance(rows, (list, tuple)) or len(rows) != 1:
                raise ValueError("SoftThinkBudget currently requires a batch size of exactly one")
            generated = list(rows[0][self.prompt_length:])
            vocab_size = int(scores.shape[-1])
        except (AttributeError, IndexError, TypeError, ValueError) as exc:
            if isinstance(exc, ValueError) and "batch size" in str(exc):
                raise
            raise ValueError("SoftThinkBudget expects 2-D input_ids and a logits tensor") from exc

        if not self._forcing:
            open_at = _find_subsequence(generated, self.open_ids)
            if open_at < 0:
                return scores
            content_start = open_at + len(self.open_ids)
            trace = generated[content_start:]
            close_at = _find_subsequence(trace, self.close_ids)
            if close_at >= 0:
                self.closed = True
                return scores
            partial_close = _longest_suffix_prefix(trace, self.close_ids)
            visible_think_tokens = len(trace) - partial_close
            if visible_think_tokens < self.max_think_tokens:
                return scores
            self._forcing = True
            self._force_start = len(generated) - partial_close
            self._next_close_index = partial_close

        assert self._force_start is not None
        forced_region = generated[self._force_start:]
        while self._next_close_index < len(forced_region):
            observed = forced_region[self._next_close_index]
            expected = self.close_ids[self._next_close_index]
            if observed != expected:
                # The token stream diverged from our forced sequence (e.g. caller
                # reused this stateful processor with an unrelated generation).
                raise ValueError("generated token stream diverged while forcing close marker")
            self._next_close_index += 1

        if self._next_close_index >= len(self.close_ids):
            self.closed = True
            return scores

        target_id = int(self.close_ids[self._next_close_index])
        if target_id < 0 or target_id >= vocab_size:
            raise ValueError(f"close-marker token id {target_id} is outside logits vocabulary size {vocab_size}")
        forced_scores = scores.clone()
        forced_scores.fill_(float("-inf"))
        forced_scores[:, target_id] = 0.0
        self.forced = True
        return forced_scores
