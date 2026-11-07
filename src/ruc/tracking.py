"""Experiment tracking. Weights & Biases when it is installed and configured, a local JSONL log always.

Every run writes runs/<name>/log.jsonl, so nothing depends on W&B being reachable (Kaggle without internet, offline CI).
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path


def git_hash(root: str | Path | None = None) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=root, stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


class LocalTracker:
    def __init__(self, run_dir: str | Path, config: dict | None = None):
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "log.jsonl"
        self._t0 = time.time()
        if config is not None:
            (self.dir / "config.json").write_text(json.dumps(config, indent=1, default=str), encoding="utf-8")

    def log(self, data: dict, step: int | None = None) -> None:
        rec = {"t": round(time.time() - self._t0, 2), **({"step": step} if step is not None else {}), **data}
        with open(self.path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(rec, default=float) + "\n")

    def finish(self) -> None:
        pass


class WandbTracker(LocalTracker):
    """Local log plus W&B. Falls back silently to local-only if wandb is missing or init fails."""

    def __init__(self, run_dir, config, project: str = "roman-urdu-classifier", name: str | None = None):
        super().__init__(run_dir, config)
        self._run = None
        try:
            import wandb

            mode = "online" if os.environ.get("WANDB_API_KEY") else "offline"
            self._run = wandb.init(project=project, name=name, config=config, mode=mode, reinit=True)
        except Exception as e:  # tracking must never kill a training run
            self.log({"wandb_error": str(e)[:200]})

    def log(self, data, step=None):
        super().log(data, step)
        if self._run is not None:
            try:
                self._run.log(data, step=step)
            except Exception:
                pass

    def finish(self):
        if self._run is not None:
            try:
                self._run.finish()
            except Exception:
                pass


def make_tracker(run_dir, config, use_wandb: bool = True, project: str = "roman-urdu-classifier", name: str | None = None):
    return WandbTracker(run_dir, config, project, name) if use_wandb else LocalTracker(run_dir, config)
