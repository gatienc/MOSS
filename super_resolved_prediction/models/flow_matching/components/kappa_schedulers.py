"""Schedule for the interpolation mixture weight ``kappa_t`` of discrete flow matching."""

from typing import cast

import torch
from torch import Tensor


class LinearKappaScheduler:
    """Sample the linear schedule ``kappa_t = t`` with ``t ~ Uniform(0, 1)``.

    Kept as a reference baseline alongside ``CubicKappaScheduler``.
    """

    def sample(self, batch_size: int, device: torch.device) -> Tensor:
        """Sample ``t ~ Uniform(0, 1)``."""
        return torch.rand(batch_size, device=device)


class CubicKappaScheduler:
    """Sample the cubic-schedule mixture weight ``kappa(u)`` with ``u ~ Uniform(0, 1)``.

    Evaluates::

        kappa(t) = -2t^3 + 3t^2 + a * (t^3 - 2t^2 + t) + b * (t^3 - t^2)

    ``kappa`` interpolates the endpoints with slopes ``a = kappa'(0)`` and ``b = kappa'(1)``;
    ``(a, b) = (0, 2)`` gives ``kappa(t) = t^2``, the MOSS-Flow default.
    """

    def __init__(self, a: float = 0.0, b: float = 2.0) -> None:
        self.a = a
        self.b = b
        cubic, quadratic, linear = self._coefficients(a, b)
        # kappa' is a quadratic; require it to stay nonnegative on [0, 1] so the
        # sampled weights follow a proper (non-degenerate) distribution.
        candidates = [0.0, 1.0]
        if cubic > 0:
            vertex = -quadratic / (3 * cubic)
            if 0 < vertex < 1:
                candidates.append(vertex)
        minimum = min(3 * cubic * t * t + 2 * quadratic * t + linear for t in candidates)
        if minimum < 0:
            raise ValueError(f"kappa must be non-decreasing on [0, 1]; got a={a}, b={b}")

    @staticmethod
    def _coefficients(a: float, b: float) -> tuple[float, float, float]:
        """Return the ``(t^3, t^2, t)`` coefficients of the expanded cubic."""
        return a + b - 2.0, 3.0 - 2.0 * a - b, a

    def __call__(self, t: float | Tensor) -> float | Tensor:
        """Evaluate the cubic schedule at ``t``."""
        cubic, quadratic, linear = self._coefficients(self.a, self.b)
        return cubic * t**3 + quadratic * t**2 + linear * t

    def sample(self, batch_size: int, device: torch.device) -> Tensor:
        """Sample ``kappa = kappa(u)`` with ``u ~ Uniform(0, 1)``."""
        return cast(Tensor, self(torch.rand(batch_size, device=device)))
