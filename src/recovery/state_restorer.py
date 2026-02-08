"""
State restoration from checkpoints during recovery.

When a failure is detected, the controller transitions the job to the
Recovering state, then to Scheduling with checkpoint restore enabled.
This module coordinates the restoration process: loading checkpoint
metadata, restoring operator state tables, and resuming from the
last consistent snapshot.

Reference:
  crates/arroyo-controller/src/states/recovering.rs
  crates/arroyo-controller/src/states/scheduling.rs (restore path)
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from ..state.parquet_backend import CheckpointMetadata, ParquetBackend
from ..state.table_manager import TableManager
from ..recovery.failure_detector import FailureEvent

logger = logging.getLogger(__name__)


@dataclass
class RecoveryPlan:
    """A plan for restoring job state from a checkpoint.

    Attributes:
        failure_event: The failure that triggered recovery.
        checkpoint_epoch: The checkpoint epoch to restore from.
        checkpoint_metadata: Metadata of the checkpoint to restore.
        operators_to_restore: List of operator IDs to restore.
        estimated_bytes: Estimated total bytes to download.
    """

    failure_event: FailureEvent
    checkpoint_epoch: int
    checkpoint_metadata: CheckpointMetadata
    operators_to_restore: list[str]
    estimated_bytes: int = 0


@dataclass
class RecoveryResult:
    """Result of a state restoration attempt.

    Attributes:
        success: Whether the restoration succeeded.
        epoch_restored: The checkpoint epoch that was restored.
        operators_restored: Number of operators successfully restored.
        bytes_loaded: Total bytes loaded from storage.
        duration_seconds: Time taken for the restoration.
        watermarks: Per-operator watermarks from the restored checkpoint.
        error: Error message if restoration failed.
    """

    success: bool
    epoch_restored: int
    operators_restored: int = 0
    bytes_loaded: int = 0
    duration_seconds: float = 0.0
    watermarks: dict[str, float | None] = field(default_factory=dict)
    error: str | None = None


class StateRestorer:
    """Coordinates state restoration from checkpoints during recovery.

    Follows Arroyo's recovery flow:
    1. Identify the latest completed checkpoint.
    2. Load checkpoint metadata.
    3. For each operator subtask, download and restore state tables.
    4. Resume processing from the restored epoch.

    Attributes:
        backend: The Parquet backend for loading checkpoint data.
        job_id: The job being recovered.
        max_retries: Maximum number of recovery attempts before giving up.
        retry_count: Number of recovery attempts so far.
    """

    def __init__(
        self,
        backend: ParquetBackend,
        job_id: str,
        max_retries: int = 3,
    ) -> None:
        """Initialize the state restorer.

        Args:
            backend: The Parquet backend for checkpoint data.
            job_id: The job identifier.
            max_retries: Maximum recovery attempts before fatal failure.
        """
        self.backend = backend
        self.job_id = job_id
        self.max_retries = max_retries
        self.retry_count = 0

    def plan_recovery(
        self,
        failure_event: FailureEvent,
        target_epoch: int | None = None,
    ) -> RecoveryPlan | None:
        """Create a recovery plan from the latest (or specified) checkpoint.

        Args:
            failure_event: The failure that triggered recovery.
            target_epoch: Specific epoch to restore from. If None, the
                latest completed checkpoint is used.

        Returns:
            A RecoveryPlan describing what to restore, or None if no
            checkpoint is available for recovery.
        """
        if target_epoch is not None:
            metadata = self.backend.load_checkpoint_metadata(
                self.job_id, target_epoch
            )
        else:
            metadata = self.backend.find_latest_checkpoint(self.job_id)

        if metadata is None:
            logger.error(
                "No checkpoint available for recovery (job=%s)", self.job_id
            )
            return None

        plan = RecoveryPlan(
            failure_event=failure_event,
            checkpoint_epoch=metadata.epoch,
            checkpoint_metadata=metadata,
            operators_to_restore=list(metadata.operator_ids),
            estimated_bytes=metadata.total_bytes,
        )

        logger.info(
            "Recovery plan created: restore from epoch %d (%d operators, ~%d bytes)",
            plan.checkpoint_epoch,
            len(plan.operators_to_restore),
            plan.estimated_bytes,
        )
        return plan

    def execute_recovery(
        self,
        plan: RecoveryPlan,
        table_managers: dict[str, TableManager],
    ) -> RecoveryResult:
        """Execute a recovery plan by restoring operator state.

        Args:
            plan: The recovery plan to execute.
            table_managers: Mapping of operator_id -> TableManager for
                each operator that needs restoration.

        Returns:
            A RecoveryResult describing the outcome.
        """
        self.retry_count += 1
        start_time = time.time()

        if self.retry_count > self.max_retries:
            logger.error(
                "Recovery retry limit exceeded (%d/%d)",
                self.retry_count,
                self.max_retries,
            )
            return RecoveryResult(
                success=False,
                epoch_restored=plan.checkpoint_epoch,
                error=f"Retry limit exceeded ({self.retry_count}/{self.max_retries})",
            )

        logger.info(
            "Executing recovery (attempt %d/%d): restoring from epoch %d",
            self.retry_count,
            self.max_retries,
            plan.checkpoint_epoch,
        )

        operators_restored = 0
        bytes_loaded = 0
        watermarks: dict[str, float | None] = {}

        for operator_id in plan.operators_to_restore:
            tm = table_managers.get(operator_id)
            if tm is None:
                logger.warning(
                    "No TableManager for operator %s, skipping", operator_id
                )
                continue

            try:
                watermark = tm.restore(plan.checkpoint_epoch)
                watermarks[operator_id] = watermark
                operators_restored += 1

                # Estimate bytes loaded from metadata
                op_meta = self.backend.load_operator_checkpoint_metadata(
                    self.job_id, plan.checkpoint_epoch, operator_id
                )
                if op_meta:
                    bytes_loaded += op_meta.bytes_written

            except Exception as e:
                logger.error(
                    "Failed to restore operator %s: %s", operator_id, e
                )
                duration = time.time() - start_time
                return RecoveryResult(
                    success=False,
                    epoch_restored=plan.checkpoint_epoch,
                    operators_restored=operators_restored,
                    bytes_loaded=bytes_loaded,
                    duration_seconds=duration,
                    watermarks=watermarks,
                    error=f"Failed to restore operator {operator_id}: {e}",
                )

        duration = time.time() - start_time
        logger.info(
            "Recovery complete: epoch=%d, %d operators restored, "
            "%d bytes loaded, %.3fs",
            plan.checkpoint_epoch,
            operators_restored,
            bytes_loaded,
            duration,
        )

        return RecoveryResult(
            success=True,
            epoch_restored=plan.checkpoint_epoch,
            operators_restored=operators_restored,
            bytes_loaded=bytes_loaded,
            duration_seconds=duration,
            watermarks=watermarks,
        )

    def reset_retry_count(self) -> None:
        """Reset the retry counter after a successful run period."""
        self.retry_count = 0
