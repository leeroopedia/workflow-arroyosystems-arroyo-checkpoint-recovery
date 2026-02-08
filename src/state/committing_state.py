"""
Two-phase commit tracking state.

After a checkpoint completes, sinks that support exactly-once semantics
(e.g., filesystem, Delta Lake, Iceberg) need to finalize their staged
output. The CommittingState tracks which operator subtasks still need
to acknowledge their commit phase.

Reference: crates/arroyo-state/src/committing_state.rs
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class CommittingState:
    """Tracks two-phase commit progress after checkpoint completion.

    In the two-phase commit protocol:
    1. During checkpointing (phase 1), sinks write data to temporary staging
       locations and produce ``commit_data`` describing what was staged.
    2. After the checkpoint is confirmed durable (phase 2), the controller
       sends commit_data to workers. Sinks finalize output by moving staged
       files to their final locations.

    This class tracks which subtasks still need to acknowledge phase 2.

    Attributes:
        checkpoint_id: The checkpoint this commit belongs to.
        epoch: The checkpoint epoch number.
        commit_data: Mapping of operator_id -> subtask_index -> serialized
            commit payload. Contains the information each sink subtask needs
            to finalize its output.
        pending_subtasks: Set of (operator_id, subtask_index) pairs that
            have not yet acknowledged commit completion.
    """

    checkpoint_id: str
    epoch: int
    commit_data: dict[str, dict[int, bytes]] = field(default_factory=dict)
    pending_subtasks: set[tuple[str, int]] = field(default_factory=set)

    def __post_init__(self) -> None:
        if not self.pending_subtasks:
            for op_id, subtasks in self.commit_data.items():
                for subtask_idx in subtasks:
                    self.pending_subtasks.add((op_id, subtask_idx))
        logger.info(
            "CommittingState created for checkpoint %s (epoch=%d): "
            "%d subtasks pending commit",
            self.checkpoint_id,
            self.epoch,
            len(self.pending_subtasks),
        )

    def subtask_committed(self, operator_id: str, subtask_index: int) -> None:
        """Record that a subtask has completed its commit phase.

        Args:
            operator_id: The operator that completed.
            subtask_index: The subtask index within that operator.
        """
        key = (operator_id, subtask_index)
        self.pending_subtasks.discard(key)
        logger.debug(
            "Commit acknowledged: operator=%s subtask=%d (%d remaining)",
            operator_id,
            subtask_index,
            len(self.pending_subtasks),
        )

    def done(self) -> bool:
        """Check whether all subtasks have committed."""
        return len(self.pending_subtasks) == 0

    def committing_data_for_operator(self, operator_id: str) -> dict[int, bytes]:
        """Get the commit data for a specific operator.

        Args:
            operator_id: The operator to retrieve commit data for.

        Returns:
            Mapping of subtask_index -> commit payload bytes. Only includes
            subtasks that have not yet committed.
        """
        all_data = self.commit_data.get(operator_id, {})
        return {
            idx: data
            for idx, data in all_data.items()
            if (operator_id, idx) in self.pending_subtasks
        }
