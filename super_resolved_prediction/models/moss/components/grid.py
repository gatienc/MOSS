"""The prediction grid shared by MOSS-Lite and MOSS-Flow."""

from collections.abc import Sequence


def target_grid(
    input_shape: Sequence[int], input_gsd: float, target_gsd: float
) -> tuple[int, int]:
    """Return the ``target_gsd`` grid over the footprint of an input grid.

    Each side is ``input_side * input_gsd / target_gsd``, which must be an integer: GSDs such as
    ``512 / 51`` are floats, so the check allows a 1e-6 pixel tolerance.

    Args:
        input_shape: Shape whose last two dimensions are the input grid, e.g. (B, T, C, H, W).
        input_gsd: Exact ground sampling distance of the input pixels, in metres.
        target_gsd: Ground sampling distance of the prediction grid, in metres.
    """
    shape: list[int] = []
    for side in input_shape[-2:]:
        scaled = side * input_gsd / target_gsd
        if abs(scaled - round(scaled)) > 1e-6:
            raise ValueError(
                f"target_gsd={target_gsd} does not produce an integral grid "
                f"from input side {side} at input_gsd={input_gsd}"
            )
        shape.append(round(scaled))
    return shape[0], shape[1]
