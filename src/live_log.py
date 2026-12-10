"""Live training log for the CLI dashboard (cli.py): one JSON object per line in <run dir>/live.jsonl.

Lines: {"event": "begin", "max_steps": N, ...} once, then {"event": "log", "step": i, ...every numeric value TRL logs}
and {"event": "end"}. The CLI shows whatever numeric keys arrive, so TRL renaming a metric breaks nothing.
"""
import json
import time
from pathlib import Path

from transformers import TrainerCallback


class LiveLog(TrainerCallback):
    def __init__(self, path, stage, seed):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("")
        self.stage, self.seed = stage, seed

    def _write(self, **rec):
        with open(self.path, "a") as f:
            f.write(json.dumps({"t": round(time.time(), 2), "stage": self.stage, "seed": self.seed, **rec}) + "\n")

    def on_train_begin(self, args, state, control, **kw):
        self._write(event="begin", max_steps=state.max_steps, epochs=args.num_train_epochs)

    def on_log(self, args, state, control, logs=None, **kw):
        nums = {k: v for k, v in (logs or {}).items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
        self._write(event="log", step=state.global_step, max_steps=state.max_steps, **nums)

    def on_train_end(self, args, state, control, **kw):
        self._write(event="end", step=state.global_step, max_steps=state.max_steps)
