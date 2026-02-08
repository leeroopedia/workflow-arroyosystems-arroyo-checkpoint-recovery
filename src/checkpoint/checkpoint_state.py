"""
Distributed checkpoint coordination state.

The CheckpointState tracks which operators and subtasks have completed their
checkpoint for a given epoch. The controller creates one CheckpointState per
active checkpoint and feeds it completion events as subtasks report back.
When all expected subtasks have reported, the checkpoint is complete and
metadata is persisted to storage.

Reference: crates/arroyo-state/src/checkpoint_state.rs
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from ..state.committing_state import CommittingState

logger = logging.getLogger(__name__)


@dataclass
class OperatorCheckpointProgress:
    """Tracks checkpoint completion for a single operator across its subtasks.

    Attributes:
        operator_id: Unique identifier for this operator.
        total_subtasks: Expected number of subtasks that must report.
        completed_subtasks: Number of subtasks that have finished.
        subtask_metadata: Per-subtask checkpoint metadata (file paths, sizes).
        bytes_written: Total bytes checkpointed by this operator.
        start_time: When the first subtask started checkpointing.
        finish_time: When the last subtask finished checkpointing.
        watermarks: Per-subtask watermark timestamps.
    """

    operator_id: str
    total_subtasks: int
    completed_subtasks: int = 0
    subtask_metadata: dict[int, dict[str, Any]] = field(default_factory=dict)
    bytes_written: int = 0
    start_time: float | None = None
    finish_time: float | None = None
    watermarks: dict[int, float | None] = field(default_factory=dict)

    @property
    def is_complete(self) -> bool:
        return self.completed_subtasks >= self.total_subtasks


@dataclass
class CheckpointState:
    """Coordinates a distributed checkpoint across all operators and subtasks.

    This is the controller-side checkpoint tracker. It is created when a new
    checkpoint epoch begins and accumulates completion notifications from
    individual operator subtasks. When all subtasks have reported, the
    checkpoint is marked complete and metadata can be persisted.

    Attributes:
        job_id: The job this checkpoint belongs to.
        checkpoint_id: Unique identifier for this checkpoint instance.
        epoch: The checkpoint epoch number.
        min_epoch: Minimum epoch to retain for recovery.
        start_time: When the checkpoint was initiated.
        operator_progress: Per-operator completion tracking.
        commit_data: Two-phase commit metadata collected from sinks.
    """

    job_id: str
    checkpoint_id: str
    epoch: int
    min_epoch: int
    start_time: float = field(default_factory=time.time)
    operator_progress: dict[str, OperatorCheckpointProgress] = field(
        default_factory=dict
    )
    commit_data: dict[str, dict[int, bytes]] = field(default_factory=dict)

    @classmethod
    def new(
        cls,
        job_id: str,
        epoch: int,
        min_epoch: int,
        operators: dict[str, int],
    ) -> CheckpointState:
        """Create a new checkpoint state tracking the given operators.

        Args:
            job_id: The job identifier.
            epoch: The checkpoint epoch number.
            min_epoch: Minimum epoch to retain.
            operators: Mapping of operator_id -> expected subtask count.

        Returns:
            A new CheckpointState ready to receive subtask completions.
        """
        progress = {}
        for op_id, subtask_count in operators.items():
            progress[op_id] = OperatorCheckpointProgress(
                operator_id=op_id,
                total_subtasks=subtask_count,
            )

        checkpoint_id = f"chk-{job_id}-{epoch}"
        state = cls(
            job_id=job_id,
            checkpoint_id=checkpoint_id,
            epoch=epoch,
            min_epoch=min_epoch,
            operator_progress=progress,
        )
        logger.info(
            "Checkpoint %s started: epoch=%d, tracking %d operators (%d total subtasks)",
            checkpoint_id,
            epoch,
            len(operators),
            sum(operators.values()),
        )
        return state

    def finish_subtask(
        self,
        operator_id: str,
        subtask_index: int,
        metadata: dict[str, Any],
        bytes_written: int = 0,
        watermark: float | None = None,
        commit_data: bytes | None = None,
    ) -> None:
        """Record that a subtask has finished its checkpoint.

        Args:
            operator_id: Which operator the subtask belongs to.
            subtask_index: The subtask index within the operator.
            metadata: Checkpoint metadata (file paths, offsets, etc.).
            bytes_written: Number of bytes written by this subtask.
            watermark: The subtask's current watermark timestamp.
            commit_data: Optional two-phase commit data for sinks.

        Raises:
            ValueError: If the operator_id is not being tracked.
        """
        if operator_id not in self.operator_progress:
            raise ValueError(
                f"Unknown operator '{operator_id}' in checkpoint {self.checkpoint_id}"
            )

        progress = self.operator_progress[operator_id]

        if progress.start_time is None:
            progress.start_time = time.time()

        progress.subtask_metadata[subtask_index] = metadata
        progress.bytes_written += bytes_written
        progress.watermarks[subtask_index] = watermark
        progress.completed_subtasks += 1

        if commit_data is not None:
            if operator_id not in self.commit_data:
                self.commit_data[operator_id] = {}
            self.commit_data[operator_id][subtask_index] = commit_data

        logger.debug(
            "Checkpoint %s: operator=%s subtask=%d complete (%d/%d)",
            self.checkpoint_id,
            operator_id,
            subtask_index,
            progress.completed_subtasks,
            progress.total_subtasks,
        )

        if progress.is_complete:
            progress.finish_time = time.time()
            duration = progress.finish_time - (progress.start_time or progress.finish_time)
            logger.info(
                "Checkpoint %s: operator=%s fully checkpointed "
                "(%d subtasks, %d bytes, %.3fs)",
                self.checkpoint_id,
                operator_id,
                progress.total_subtasks,
                progress.bytes_written,
                duration,
            )

    def done(self) -> bool:
        """Check whether all operators have completed their checkpoint."""
        return all(p.is_complete for p in self.operator_progress.values())

    def committing_state(self) -> CommittingState | None:
        """Build a CommittingState if any operators produced commit data.

        Returns:
            A CommittingState with the collected commit data, or None if
            no two-phase commit is needed.
        """
        if not self.commit_data:
            return None
        return CommittingState(
            checkpoint_id=self.checkpoint_id,
            epoch=self.epoch,
            commit_data=dict(self.commit_data),
        )

    def summary(self) -> dict[str, Any]:
        """Return a summary of checkpoint progress for logging/monitoring."""
        total_subtasks = sum(p.total_subtasks for p in self.operator_progress.values())
        completed_subtasks = sum(
            p.completed_subtasks for p in self.operator_progress.values()
        )
        total_bytes = sum(p.bytes_written for p in self.operator_progress.values())
        elapsed = time.time() - self.start_time

        return {
            "checkpoint_id": self.checkpoint_id,
            "epoch": self.epoch,
            "operators": len(self.operator_progress),
            "subtasks_completed": completed_subtasks,
            "subtasks_total": total_subtasks,
            "bytes_written": total_bytes,
            "elapsed_seconds": round(elapsed, 3),
            "done": self.done(),
        }
