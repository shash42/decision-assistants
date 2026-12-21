"""Single-turn forecast taskset. Privileged text is for the PRIME scorer only."""

import json
from pathlib import Path
from typing import Literal

import verifiers.v1 as vf


class Data(vf.TaskData):
    teacher_prompt: str
    thinking: Literal["high", "off"] = "high"


class Forecast(vf.Task[Data, vf.State, vf.TaskConfig]):
    @vf.stop
    async def single_turn(self, trace: vf.Trace) -> bool:
        return trace.num_turns >= 1


class TasksetConfig(vf.TasksetConfig):
    data: Path
    thinking: Literal["high", "off"] = "high"


class DistillationTaskset(vf.Taskset[Forecast, TasksetConfig]):
    def load(self):
        with self.config.data.open() as source:
            return [Forecast(Data(idx=idx, prompt=row["student"], teacher_prompt=row["teacher"],
                                  thinking=self.config.thinking), vf.TaskConfig())
                    for idx, row in enumerate(map(json.loads, source))]


__all__ = ["DistillationTaskset"]
