"""Observe OpenAI-compatible SSE metering without counting chunks as tokens."""
from __future__ import annotations

import json
import math
import re
from typing import Any


def _number(value: Any, *, integer: bool = False) -> float | int | None:
    if not isinstance(value, (float, int)) or isinstance(value, bool) or not 0 <= value <= 2**53 - 1:
        return None
    if not math.isfinite(value) or (integer and int(value) != value):
        return None
    return int(value) if integer else float(value)


class CompletionStats:
    def __init__(self, prompt_estimate: int):
        self.prompt_tokens = prompt_estimate
        self._predicted = 0
        self._completion = None
        self._tps = 0.0
        self.first = False
        self.error = False
        self.finished = False
        self.output = False
        self._got_prompt = False

    @property
    def tokens(self) -> int:
        return self._predicted if self._completion is None else self._completion

    @property
    def tps(self) -> float:
        if self.tokens < 4 or (self._predicted and self._predicted < 4):
            return 0.0
        return self._tps

    def observe(self, event: Any) -> bool:
        """Return True once, when content or reasoning starts."""
        if not isinstance(event, dict):
            return False
        if event.get("error"):
            self.error = True
        tim = event.get("timings")
        if isinstance(tim, dict):
            rate = _number(tim.get("predicted_per_second"))
            if rate is not None:
                self._tps = rate
            self._predicted = _number(tim.get("predicted_n"), integer=True) or self._predicted
            if not self._got_prompt:
                self.prompt_tokens = _number(tim.get("prompt_n"), integer=True) or self.prompt_tokens
        usage = event.get("usage")
        if isinstance(usage, dict):
            if (prompt := _number(usage.get("prompt_tokens"), integer=True)) is not None:
                self.prompt_tokens = prompt
                self._got_prompt = True
            if (n := _number(usage.get("completion_tokens"), integer=True)) is not None:
                self._completion = n
        choices = event.get("choices")
        if not isinstance(choices, list):
            return False
        was_first = self.first
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            reason = choice.get("finish_reason")
            self.finished |= isinstance(reason, str) and bool(reason.strip())
            delta = choice.get("delta")
            if not isinstance(delta, dict):
                continue
            visible = delta.get("content")
            if (isinstance(visible, str) and visible.strip()) or delta.get("tool_calls") or delta.get("function_call") or delta.get("audio"):
                self.output = True
            if self.output or delta.get("reasoning_content"):
                self.first = True
        return self.first and not was_first


class CompletionStream(CompletionStats):
    """Validate complete SSE frames and forward their original bytes.

    HTTP reads can end inside a code point or JSON field. Keep only the unfinished
    event, so a heartbeat or error never gets spliced into its payload.
    """

    _boundary = re.compile(rb"\r?\n\r?\n")
    _limit = 8 * 1024 * 1024

    def __init__(self, prompt_estimate: int):
        super().__init__(prompt_estimate)
        self._pending = bytearray()
        self.done = False
        self.failure = ""

    def _observe_frame(self, frame: bytes) -> None:
        fields = (line[5:].strip() for line in frame.splitlines() if line.startswith(b"data:"))
        raw = b"\n".join(fields).strip()
        if not raw:
            return
        if raw == b"[DONE]":
            if self.error or self.finished or self.output:
                self.done = True
            else:
                # A role or reasoning followed only by [DONE] is an empty completion.
                self.failure = "推理流未返回正文"
            return
        try:
            event = json.loads(raw.decode("utf-8"))
            if not isinstance(event, dict):
                raise ValueError("expected a chunk object")
        except (ValueError, RecursionError):
            self.failure = "推理流数据损坏，请重试。"
            return
        self.observe(event)

    def feed(self, chunk: bytes, *, eof: bool = False) -> bytes:
        """Return only the validated prefix, stopping exactly at [DONE]."""
        if self.done or self.failure:
            return b""
        # A delimiter can straddle the last three bytes of the previous read.
        scan = max(0, len(self._pending) - 3)
        self._pending.extend(chunk)
        start = 0
        while start < len(self._pending):
            match = self._boundary.search(self._pending, scan)
            end = match.end() if match else len(self._pending)
            if end - start > self._limit:
                self.failure = "推理流单帧过大，请重试。"
                break
            if not match and not eof:
                break
            self._observe_frame(self._pending[start:end])
            if self.failure:
                break
            start = scan = end
            if self.done:
                break
        wire = bytes(self._pending[:start])
        del self._pending[:start]
        if self.done or self.failure or eof:
            self._pending.clear()
            if not self.failure and not self.error:
                if not self.output:
                    self.failure = "推理流未返回正文"
                elif not (self.finished or self.done):
                    self.failure = "推理流提前结束，回复不完整，请重试。"
        return wire
