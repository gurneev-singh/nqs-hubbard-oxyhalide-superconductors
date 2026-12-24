"""Atomic native-WSL checkpointing (outside OneDrive) for long VMC runs."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from flax import serialization


def default_run_dir(run_name: str, base_dir: str | Path | None = None) -> Path:
    """Return run directory on native Linux ext4 or /kaggle/working (never OneDrive /mnt/c)."""
    if base_dir is not None:
        root = Path(base_dir)
    elif Path("/kaggle/working").exists():
        root = Path("/kaggle/working/nqs_runs")
    else:
        root = Path.home() / "nqs_runs"
    run_dir = root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_bytes(data)
    os.replace(tmp_path, path)


def _atomic_write_text(path: Path, text: str) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def save_checkpoint(
    run_dir: Path,
    *,
    step: int,
    stage: str,
    variables: Any,
    opt_state: Any,
    sampler_state: Any,
    metrics: dict[str, Any],
    spring_updates: Any | None = None,
    tag: str = "latest",
) -> Path:
    """Atomically write Flax variables, optimizer state, sampler walkers, and metadata."""
    ckpt_dir = run_dir / "checkpoints" / tag
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    _atomic_write_bytes(ckpt_dir / "variables.mpack", serialization.to_bytes(variables))
    _atomic_write_bytes(ckpt_dir / "opt_state.mpack", serialization.to_bytes(opt_state))
    _atomic_write_bytes(ckpt_dir / "sampler_state.mpack", serialization.to_bytes(sampler_state))
    if spring_updates is not None:
        _atomic_write_bytes(
            ckpt_dir / "spring_updates.mpack",
            serialization.to_bytes(spring_updates),
        )
    _atomic_write_text(
        ckpt_dir / "meta.json",
        json.dumps({"step": step, "stage": stage, **metrics}, indent=2, sort_keys=True),
    )
    return ckpt_dir


def load_spring_updates(ckpt_dir: Path, template: Any) -> Any | None:
    """Restore optional SPRING _old_updates buffer if present in checkpoint."""
    path = ckpt_dir / "spring_updates.mpack"
    if not path.exists() or template is None:
        return None
    return serialization.from_bytes(template, path.read_bytes())


def load_checkpoint(
    ckpt_dir: Path,
    *,
    variables_template: Any,
    opt_state_template: Any,
    sampler_state_template: Any,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Restore variables, optimizer state, sampler walkers, and metadata from checkpoint."""
    variables = serialization.from_bytes(
        variables_template, (ckpt_dir / "variables.mpack").read_bytes()
    )
    opt_state = (
        serialization.from_bytes(opt_state_template, (ckpt_dir / "opt_state.mpack").read_bytes())
        if opt_state_template is not None
        else None
    )
    sampler_state = serialization.from_bytes(
        sampler_state_template, (ckpt_dir / "sampler_state.mpack").read_bytes()
    )
    meta = json.loads((ckpt_dir / "meta.json").read_text(encoding="utf-8"))
    return variables, opt_state, sampler_state, meta


def append_metrics_jsonl(run_dir: Path, record: dict[str, Any]) -> None:
    """Append a single flushed JSON line to ~/nqs_runs/<run_name>/metrics.jsonl."""
    log_path = run_dir / "metrics.jsonl"
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")
        fh.flush()
