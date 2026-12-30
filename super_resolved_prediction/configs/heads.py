"""Prediction-head configuration definitions."""

from hydra_zen import builds, make_config

from super_resolved_prediction.models.moss.components.heads import ProgressiveUpsampleHead

## Head Configs

# Each head config provides a ``head`` field that overrides the model's
# ``seg_head`` parameter.
# SR heads consume the U-TAE decoder output, so ``feature_dim`` interpolates
# ``${model.encoder.utae_decoder_widths[0]}``: changing the U-TAE widths updates every
# head automatically. Binary experiments override ``head.num_classes=1`` from their
# recipe instead of selecting a dedicated binary head config.

# Default SR head for every task: direct mode — one bilinear hop to the target grid, then the
# classification path: two refinement conv3×3 (64, 32) and the conv3×3 classifier. Flow matching
# conditions on the bilinear features and skips the classification path.
DirectHeadConfig = make_config(
    head=builds(
        ProgressiveUpsampleHead,
        feature_dim="${model.encoder.utae_decoder_widths[0]}",
        num_classes="${model.num_classes}",
        last_refine_hidden_dim=[64, 32],
        norm="batch",
        use_target_doy_film=False,
        feature_dropout=0.0,
    ),
)
