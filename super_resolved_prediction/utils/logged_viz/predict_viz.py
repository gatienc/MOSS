"""Standalone test visualization: generate comparison figures from a trained model.

The categorical comparison generators are used by :class:`SegmentationTestVisualizer` and
:class:`FlowTestVisualizer`.
"""

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import wandb
from lightning.pytorch.loggers import WandbLogger
from matplotlib.colors import ListedColormap
from torch import Tensor

from super_resolved_prediction.utils.datamodule import VisualisationDataModule
from super_resolved_prediction.utils.logging.logging_utils import log_media_references

log = logging.getLogger(__name__)


def _normalize_s2_rgb(s2_rgb: Tensor) -> np.ndarray:
    """Apply quantile normalization (2%-98%) to S2 RGB ``(3, H, W)`` for display."""
    arr = s2_rgb.numpy()
    c, h, w = arr.shape
    flat = arr.reshape(c, h * w)
    low = np.quantile(flat, 0.02, axis=1, keepdims=True)
    high = np.quantile(flat, 0.98, axis=1, keepdims=True)
    normed = np.clip((flat - low) / (high - low + 1e-5), 0, 1)
    return normed.reshape(c, h, w).transpose(1, 2, 0)


def _render_comparison_fig(
    s2_rgb: Tensor,
    target: Tensor,
    preds: Tensor,
    idx: int,
    cmap: ListedColormap,
    num_classes: int,
    ignore_index: int | None,
    *,
    flow: bool,
) -> plt.Figure:
    """Render a 3-panel comparison figure (S2 RGB, target mask, predicted mask)."""
    s2_img = _normalize_s2_rgb(s2_rgb)
    target_np = target.numpy()
    preds_np = preds.numpy()
    if ignore_index is not None:
        void = target_np == ignore_index
        target_np = np.ma.masked_where(void, target_np)
        preds_np = np.ma.masked_where(void, preds_np)

    pred_title = "Flow-refined HR Mask" if flow else "Predicted HR Mask"
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for axis, image, title in zip(
        axes,
        (s2_img, target_np, preds_np),
        ("S2 RGB Input", "Target HR Mask", pred_title),
        strict=True,
    ):
        if title == "S2 RGB Input":
            axis.imshow(image)
        else:
            axis.imshow(image, cmap=cmap, vmin=0, vmax=num_classes - 1, interpolation="none")
        axis.set_title(title)
        axis.axis("off")

    fig.suptitle(f"Flow Test Sample {idx}" if flow else f"Test Sample {idx}")
    plt.tight_layout()
    return fig


def _move_batch_to_device(batch: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    """Move all tensors in a batch dict to *device*."""
    return {
        k: v.to(device, non_blocking=True) if isinstance(v, Tensor) else v
        for k, v in batch.items()
    }


def _generate_categorical_test_viz(
    model: Any,
    datamodule: VisualisationDataModule,
    output_dir: str | Path,
    device: torch.device | str | None,
    num_samples: int,
    ckpt_path: str | None,
    *,
    flow: bool,
) -> list[Path]:
    """Run inference on test samples and save 3-panel comparison figures + bare prediction PNGs."""
    device = torch.device(model.device if device is None else device)

    if ckpt_path is not None:
        log.info("Loading checkpoint from %s for test visualisation", ckpt_path)
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.on_load_checkpoint(state)
        model.load_state_dict(state["state_dict"], strict=False)

    model.eval()
    model.to(device)

    save_dir = Path(output_dir) / "test_viz"
    save_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = Path(output_dir) / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    test_loader = datamodule.test_dataloader()
    cmap = datamodule.data_test.cmap

    wandb_logger = next(
        (logger_ for logger_ in getattr(model, "loggers", []) if isinstance(logger_, WandbLogger)),
        None,
    )

    saved_paths: list[Path] = []
    wandb_images: list[Any] = []
    count = 0
    ignore_index: int | None = getattr(model, "ignore_index", None)

    with torch.no_grad():
        for batch in test_loader:
            if count >= num_samples:
                break

            batch = _move_batch_to_device(batch, device)
            if flow:
                preds, target = model.flow_visualization_step(batch)
            else:
                _, preds, target = model.model_step(batch)
            s2 = batch["s2"]

            for i in range(s2.shape[0]):
                if count >= num_samples:
                    break

                # First timestep, RGB bands (B04, B03, B02 -> indices [2, 1, 0]).
                s2_rgb = s2[i, 0, [2, 1, 0]].cpu()
                tgt = target[i].cpu()
                prd = preds[i].cpu()

                fig = _render_comparison_fig(
                    s2_rgb=s2_rgb,
                    target=tgt,
                    preds=prd,
                    idx=count,
                    cmap=cmap,
                    num_classes=model.num_classes,
                    ignore_index=ignore_index,
                    flow=flow,
                )

                path = save_dir / f"test_sample_{count:03d}.png"
                fig.savefig(str(path), dpi=150, bbox_inches="tight")

                # Bare prediction mask, one image pixel per prediction pixel;
                # pixels labelled void in the target are fully transparent.
                rgba = cmap(prd.numpy())
                if ignore_index is not None:
                    rgba[tgt.numpy() == ignore_index] = 0.0
                pred_path = pred_dir / f"pred_{count:03d}.png"
                plt.imsave(pred_path, rgba)
                if wandb_logger is not None:
                    wandb_logger.experiment.save(
                        str(pred_path.resolve()),
                        base_path=str(Path(output_dir).resolve()),
                        policy="now",
                    )
                    wandb_images.append(wandb.Image(fig))

                plt.close(fig)
                saved_paths.append(path)
                count += 1

    if count == 0:
        log.warning(
            "No test samples were processed for visualisation. "
            "Check that the test dataloader is non-empty."
        )
    else:
        log.info("Saved %d test visualisation figures to %s", count, save_dir)

    if wandb_logger is not None and wandb_images:
        try:
            wandb_logger.experiment.log({"test_viz": wandb_images})
            log.info("Logged %d figures to W&B", len(wandb_images))
        except Exception as e:
            log.warning("Failed to log figures to W&B: %s", e)

    return saved_paths


class SegmentationTestVisualizer:
    """Generate categorical comparison visualisations after test evaluation."""

    def __init__(self, num_samples: int = 5) -> None:
        self.num_samples = num_samples

    def __call__(
        self,
        model: Any,
        datamodule: VisualisationDataModule,
        output_dir: str | Path,
        ckpt_path: str | None = None,
    ) -> None:
        paths = _generate_categorical_test_viz(
            model=model,
            datamodule=datamodule,
            output_dir=output_dir,
            ckpt_path=ckpt_path,
            num_samples=self.num_samples,
            device=None,
            flow=False,
        )
        log_media_references(model.loggers, "test_viz", paths)


class FlowTestVisualizer:
    """Generate flow visualisations after test evaluation."""

    def __init__(self, num_samples: int = 5) -> None:
        self.num_samples = num_samples

    def __call__(
        self,
        model: Any,
        datamodule: VisualisationDataModule,
        output_dir: str | Path,
        ckpt_path: str | None = None,
    ) -> None:
        paths = _generate_categorical_test_viz(
            model=model,
            datamodule=datamodule,
            output_dir=output_dir,
            ckpt_path=ckpt_path,
            num_samples=self.num_samples,
            device=None,
            flow=True,
        )
        log_media_references(model.loggers, "test_viz", paths)
