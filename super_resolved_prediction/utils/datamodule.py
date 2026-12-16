"""Structural protocol describing the datamodule surface used by visualisation helpers.

Concrete ``LightningDataModule`` classes populate ``data_test`` in ``setup("test")``, which is not
visible to static checkers. This protocol documents the post-``setup("test")`` contract that
visualisation code relies on, so those helpers can carry a precise type instead of ``Any``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Protocol

from matplotlib.colors import ListedColormap

#: One batch as produced by the project dataloaders (a mapping of named tensors).
type Batch = Mapping[str, Any]


class _ColourisedDataset(Protocol):
    """Dataset exposing the class-colour map used for qualitative panels."""

    cmap: ListedColormap


class VisualisationDataModule(Protocol):
    """Datamodule surface consumed by the prediction visualisation helpers.

    Members are only guaranteed once ``setup("test")`` has run (hence ``data_test`` is treated as
    present), matching how the helpers are invoked after ``fit`` or ``test``.
    """

    data_test: _ColourisedDataset

    def test_dataloader(self) -> Iterable[Batch]: ...
