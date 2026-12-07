"""SmolVLA runner helpers that need no model: checkpoint dir resolution."""

from __future__ import annotations

from pathlib import Path

from lekiwi_control.core.config import SmolVlaConfig
from lekiwi_control.skills.smolvla import resolve_checkpoint


def test_resolve_checkpoint_local_dir_and_subfolder(tmp_path: Path) -> None:
    (tmp_path / "checkpoint-030000").mkdir()
    cfg = SmolVlaConfig(path=str(tmp_path), subfolder="checkpoint-030000")
    assert resolve_checkpoint(cfg) == str(tmp_path / "checkpoint-030000")
    assert resolve_checkpoint(SmolVlaConfig(path=str(tmp_path / "checkpoint-030000"), subfolder="checkpoint-030000")) \
        == str(tmp_path / "checkpoint-030000")                     # already the checkpoint dir
    assert resolve_checkpoint(SmolVlaConfig(path=str(tmp_path), subfolder=None)) == str(tmp_path)
