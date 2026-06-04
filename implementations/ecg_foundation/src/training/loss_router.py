from __future__ import annotations

import torch
from src.training.task_registry import TASK_REGISTRY


class LossRouter:
    """Per-sample loss routing based on record-level availability.

    For each sample in a batch, checks ``RecordAvailability`` to decide
    whether a task loss should be computed.  Tasks whose required labels
    are unavailable are masked (zero contribution).  The batch-level loss
    for each task is the mean over *only* the contributing samples.

    Dataset names are never inspected — only ``sample.availability``.
    """

    def __init__(
        self,
        active_tasks: list[str],
        task_weights: dict[str, float] | None = None,
    ):
        self.active_tasks = list(active_tasks)
        self.task_weights = task_weights or {t: 1.0 for t in active_tasks}
        for t in active_tasks:
            assert t in TASK_REGISTRY, f"Unknown task: '{t}'"

    def compute_losses(
        self,
        predictions: dict[str, torch.Tensor],
        batch: list,
    ) -> dict[str, torch.Tensor]:
        """Compute masked per-task losses for a batch.

        Parameters
        ----------
        predictions : dict[str, torch.Tensor]
            ``{task_name: tensor(B, ...)}``  model outputs.
        batch : list[ECGRecord]
            Corresponding ground-truth records.

        Returns
        -------
        dict[str, torch.Tensor]
            ``{task_name: scalar_loss}`` — only tasks with ≥1 active sample
            are included.
        """
        losses: dict[str, torch.Tensor] = {}
        for task_name in self.active_tasks:
            task_def = TASK_REGISTRY[task_name]
            req = task_def.requires_availability

            mask = torch.tensor(
                [1.0 if getattr(s.availability, req, False) else 0.0 for s in batch],
                dtype=torch.float32,
                device=self._device(predictions),
            )
            active_count = mask.sum()
            if active_count == 0:
                continue

            raw = self._raw_loss(task_name, predictions[task_name], batch, mask)
            losses[task_name] = raw * self.task_weights.get(task_name, 1.0)

        return losses

    def _raw_loss(
        self,
        task_name: str,
        pred: torch.Tensor,
        batch: list,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Placeholder: returns scalar 0.  Replaced by actual loss fns in MS-1+."""
        return torch.tensor(0.0, device=self._device({task_name: pred}))

    @staticmethod
    def _device(predictions: dict[str, torch.Tensor]) -> torch.device:
        for v in predictions.values():
            return v.device
        return torch.device("cpu")
