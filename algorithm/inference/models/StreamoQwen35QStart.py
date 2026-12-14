"""
Streamo Qwen3.5 adapter for OVO-Bench.

Backward and realtime multiple-choice questions are injected at the
annotation's `realtime` moment (the time the question becomes valid),
not at t=0 and not at the end of the video. The model still has the
remainder of the video (up to `stop_second`) to commit to an answer.
"""

from __future__ import annotations

from .StreamoQwen35 import EvalStreamoQwen35


class EvalStreamoQwen35QStart(EvalStreamoQwen35):
    def answer_wait_start_second(
        self,
        task: str,
        last_second: int,
        question_second: float,
        stop_second: float | None,
    ) -> float:
        del task, last_second, stop_second
        return float(question_second)
