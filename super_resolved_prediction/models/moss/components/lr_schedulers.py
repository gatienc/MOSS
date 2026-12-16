"""Learning-rate scheduling components."""

from torch.optim import Optimizer


class LinearWarmup:
    """Apply stateless batch-level linear warmup to an optimizer.

    The LR ramps from ``start_factor * initial_lr`` to ``initial_lr`` over ``epochs`` epochs, set
    before each optimizer step. It is layered on top of the scheduler rather than wrapping it, so
    ``ReduceLROnPlateau`` (and checkpoint resume) work through Lightning's native plumbing.
    """

    def __init__(self, epochs: int = 1, start_factor: float = 1e-4) -> None:
        self.epochs = epochs
        self.start_factor = start_factor

    def initialize(self, optimizer: Optimizer) -> None:
        """Record each parameter group's configured learning rate on the optimizer."""
        for group in optimizer.param_groups:
            group.setdefault("initial_lr", group["lr"])

    def is_active(self, epoch: int) -> bool:
        """Return whether warmup is active during an epoch."""
        return epoch < self.epochs

    def apply(
        self,
        optimizer: Optimizer,
        *,
        epoch: int,
        batch_idx: int,
        steps_per_epoch: int,
    ) -> None:
        """Set the warmup learning rate before one optimizer step."""
        if not self.is_active(epoch):
            return
        progress = (epoch + (batch_idx + 1) / steps_per_epoch) / self.epochs
        factor = self.start_factor + (1.0 - self.start_factor) * min(progress, 1.0)
        for group in optimizer.param_groups:
            if not group.get("warmup", True):
                continue
            group["lr"] = group["initial_lr"] * factor
