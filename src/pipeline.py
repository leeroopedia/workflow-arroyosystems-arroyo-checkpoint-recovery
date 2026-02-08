"""
Pipeline orchestrator: coordinates the checkpoint/recovery lifecycle.

Ties together all components to run a streaming pipeline with periodic
checkpointing, failure detection, and automatic recovery. This is the
central coordinator analogous to Arroyo's JobController and state machine.

Reference:
  crates/arroyo-controller/src/job_controller/mod.rs
  crates/arroyo-controller/src/states/running.rs
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from .checkpoint.barrier import CheckpointBarrier
from .checkpoint.checkpoint_state import CheckpointState
from .operators.base import Operator, Record
from .operators.sink import TwoPhaseCommitSink
from .operators.source import SourceOperator
from .state.parquet_backend import (
    CheckpointMetadata,
    OperatorCheckpointMetadata,
    ParquetBackend,
)
from .state.table_manager import TableManager
from .storage.provider import StorageProvider
from .recovery.failure_detector import (
    FailureDetector,
    FailureEvent,
    FailureType,
    ErrorDomain,
)
from .recovery.state_restorer import StateRestorer

logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    """Configuration for a streaming pipeline.

    Attributes:
        job_id: Unique job identifier.
        checkpoint_interval: Seconds between checkpoints.
        storage_path: Root path for checkpoint storage.
        heartbeat_timeout: Seconds before a worker is considered failed.
        max_recovery_retries: Maximum recovery attempts.
    """

    job_id: str = "pipeline-001"
    checkpoint_interval: float = 10.0
    storage_path: str = "/tmp/arroyo_checkpoints"
    heartbeat_timeout: float = 30.0
    max_recovery_retries: int = 3


class Pipeline:
    """Orchestrates a streaming pipeline with checkpoint and recovery.

    Manages the full lifecycle of a streaming dataflow graph:
    1. Operator setup and state table registration.
    2. Periodic data processing from sources through transforms to sinks.
    3. Checkpoint triggering, barrier propagation, and state serialization.
    4. Two-phase commit for exactly-once sinks.
    5. Failure detection and state restoration.

    The pipeline progresses through states similar to Arroyo's state machine:
    Running -> Checkpointing -> Committing -> Running (normal cycle)
    Running -> Recovering -> Scheduling -> Running (on failure)

    Attributes:
        config: Pipeline configuration.
        operators: Ordered list of operators in the dataflow graph.
        storage: Storage provider for checkpoint data.
        backend: Parquet backend for state persistence.
        failure_detector: Monitors worker health.
        state_restorer: Handles recovery from failures.
        epoch: Current checkpoint epoch.
        min_epoch: Minimum epoch to retain.
        last_checkpoint_time: When the last checkpoint completed.
        table_managers: Per-operator table managers.
    """

    def __init__(self, config: PipelineConfig) -> None:
        """Initialize the pipeline.

        Args:
            config: Pipeline configuration.
        """
        self.config = config
        self.operators: list[Operator] = []
        self.storage = StorageProvider(config.storage_path)
        self.backend = ParquetBackend(self.storage)
        self.failure_detector = FailureDetector(config.heartbeat_timeout)
        self.state_restorer = StateRestorer(
            self.backend, config.job_id, config.max_recovery_retries
        )
        self.epoch: int = 0
        self.min_epoch: int = 0
        self.last_checkpoint_time: float = 0.0  # Ensures first checkpoint triggers immediately
        self.table_managers: dict[str, TableManager] = {}
        self._checkpoint_state: CheckpointState | None = None

    def add_operator(self, operator: Operator) -> None:
        """Add an operator to the pipeline.

        Operators should be added in topological order (sources first,
        sinks last).

        Args:
            operator: The operator to add.
        """
        # Create and assign a TableManager for this operator
        tm = TableManager(
            operator_id=operator.operator_id,
            subtask_index=operator.subtask_index,
            backend=self.backend,
            job_id=self.config.job_id,
        )
        operator.table_manager = tm
        self.table_managers[operator.operator_id] = tm
        self.operators.append(operator)

    def setup(self) -> None:
        """Initialize all operators and their state tables."""
        logger.info("Setting up pipeline '%s' with %d operators",
                     self.config.job_id, len(self.operators))
        for op in self.operators:
            op.setup()

    def process_batch(self) -> list[Record]:
        """Process one batch of data through the pipeline.

        Sources generate records, which flow through transforms to sinks.
        This simulates one iteration of the processing loop.

        Returns:
            Records that were fed into the final operator. Note that sinks
            consume records (returning empty lists), so this returns the
            records that entered the last stage, not the sink output.
        """
        all_records: list[Record] = []

        for op in self.operators:
            if isinstance(op, SourceOperator):
                records = op.generate()
                all_records.extend(records)
            else:
                output_records = []
                for record in all_records:
                    results = op.process_record(record)
                    output_records.extend(results)
                # If this operator consumed records without emitting
                # (i.e., a sink), keep the input count for stats
                if not output_records and all_records:
                    continue
                all_records = output_records

        return all_records

    def should_checkpoint(self) -> bool:
        """Check whether it's time to trigger a new checkpoint.

        Returns:
            True if the checkpoint interval has elapsed since the last
            checkpoint and no checkpoint is currently in progress.
        """
        if self._checkpoint_state is not None:
            return False
        elapsed = time.time() - self.last_checkpoint_time
        return elapsed >= self.config.checkpoint_interval

    def trigger_checkpoint(self, then_stop: bool = False) -> CheckpointBarrier:
        """Initiate a new distributed checkpoint.

        Creates a CheckpointBarrier, sets up the CheckpointState to track
        operator completions, and returns the barrier for propagation.

        Args:
            then_stop: If True, the pipeline will stop after this
                checkpoint completes (graceful shutdown).

        Returns:
            The CheckpointBarrier to propagate through operators.
        """
        self.epoch += 1
        barrier = CheckpointBarrier(
            epoch=self.epoch,
            min_epoch=self.min_epoch,
            then_stop=then_stop,
        )

        # Build operator -> subtask_count mapping
        operator_subtasks = {}
        for op in self.operators:
            operator_subtasks[op.operator_id] = 1  # Single subtask in simulation

        self._checkpoint_state = CheckpointState.new(
            job_id=self.config.job_id,
            epoch=self.epoch,
            min_epoch=self.min_epoch,
            operators=operator_subtasks,
        )

        logger.info("Triggered checkpoint: %s", barrier)
        return barrier

    def propagate_barrier(self, barrier: CheckpointBarrier) -> None:
        """Propagate a checkpoint barrier through all operators.

        Simulates barrier flow through the dataflow graph. Each operator
        handles the barrier (flushing pending state), then its state
        tables are serialized.

        Args:
            barrier: The checkpoint barrier to propagate.
        """
        for op in self.operators:
            # Barrier alignment (trivial with single inputs in simulation)
            aligned = op.receive_barrier(0, barrier)
            if not aligned:
                continue

            # Let the operator handle the barrier (flush pending state)
            proceed = op.handle_checkpoint(barrier)
            if not proceed:
                continue

            # Serialize state tables
            tm = self.table_managers.get(op.operator_id)
            if tm is None:
                continue

            metadata = tm.checkpoint(barrier, watermark=tm.watermark)

            # Collect pre-commit data from two-phase commit sinks
            commit_data = None
            if isinstance(op, TwoPhaseCommitSink):
                commit_data = op.pre_commit_data()

            # Report subtask completion to the checkpoint state
            if self._checkpoint_state:
                self._checkpoint_state.finish_subtask(
                    operator_id=op.operator_id,
                    subtask_index=op.subtask_index,
                    metadata=metadata,
                    bytes_written=metadata.get("total_bytes", 0),
                    watermark=tm.watermark,
                    commit_data=commit_data,
                )

    def complete_checkpoint(self) -> bool:
        """Check and finalize a completed checkpoint.

        If all operators have reported, persists the checkpoint metadata
        and handles the two-phase commit for sinks.

        Returns:
            True if the checkpoint was completed, False if still in progress.
        """
        if self._checkpoint_state is None:
            return False

        if not self._checkpoint_state.done():
            return False

        # Write operator-level metadata
        for op_id, progress in self._checkpoint_state.operator_progress.items():
            table_files: dict[str, list[str]] = {}
            for subtask_meta in progress.subtask_metadata.values():
                for table_name, table_info in subtask_meta.get("tables", {}).items():
                    if table_name not in table_files:
                        table_files[table_name] = []
                    table_files[table_name].append(table_info["file_path"])

            op_meta = OperatorCheckpointMetadata(
                operator_id=op_id,
                epoch=self._checkpoint_state.epoch,
                subtask_count=progress.total_subtasks,
                watermark=next(iter(progress.watermarks.values()), None),
                start_time=progress.start_time,
                finish_time=progress.finish_time,
                table_files=table_files,
                bytes_written=progress.bytes_written,
            )
            self.backend.write_operator_checkpoint_metadata(
                self.config.job_id,
                self._checkpoint_state.epoch,
                op_meta,
            )

        # Write top-level checkpoint metadata
        chk_meta = CheckpointMetadata(
            job_id=self.config.job_id,
            epoch=self._checkpoint_state.epoch,
            min_epoch=self._checkpoint_state.min_epoch,
            start_time=self._checkpoint_state.start_time,
            finish_time=time.time(),
            operator_ids=[op.operator_id for op in self.operators],
            total_bytes=sum(
                p.bytes_written
                for p in self._checkpoint_state.operator_progress.values()
            ),
        )
        self.backend.write_checkpoint_metadata(self.config.job_id, chk_meta)

        # Handle two-phase commit
        committing = self._checkpoint_state.committing_state()
        if committing is not None:
            logger.info("Starting two-phase commit for epoch %d", self.epoch)
            for op in self.operators:
                if isinstance(op, TwoPhaseCommitSink):
                    data = committing.committing_data_for_operator(op.operator_id)
                    if data:
                        op.handle_commit(self.epoch, data)
                        committing.subtask_committed(
                            op.operator_id, op.subtask_index
                        )

        # Cleanup old checkpoints
        new_min = max(0, self.epoch - 2)
        if new_min > self.min_epoch:
            self.backend.cleanup_checkpoint(
                self.config.job_id, self.min_epoch, new_min
            )
            self.min_epoch = new_min

        self.last_checkpoint_time = time.time()
        elapsed = self.last_checkpoint_time - self._checkpoint_state.start_time
        logger.info(
            "Checkpoint epoch %d completed (%.3fs, %d bytes)",
            self.epoch,
            elapsed,
            chk_meta.total_bytes,
        )

        self._checkpoint_state = None
        return True

    def recover(self, failure: FailureEvent) -> bool:
        """Recover from a failure by restoring the last checkpoint.

        Args:
            failure: The failure event that triggered recovery.

        Returns:
            True if recovery succeeded, False otherwise.
        """
        logger.warning(
            "Starting recovery: %s (reason: %s)",
            failure.failure_type.name,
            failure.reason,
        )

        plan = self.state_restorer.plan_recovery(failure)
        if plan is None:
            logger.error("No checkpoint available for recovery")
            return False

        # Clean up sink staging files
        for op in self.operators:
            if isinstance(op, TwoPhaseCommitSink):
                op.cleanup_staging()

        result = self.state_restorer.execute_recovery(plan, self.table_managers)

        if result.success:
            self.epoch = result.epoch_restored
            self.last_checkpoint_time = time.time()
            self._checkpoint_state = None
            self.state_restorer.reset_retry_count()

            # Restore source offsets
            for op in self.operators:
                if isinstance(op, SourceOperator):
                    op.restore_offset(result.epoch_restored)

            logger.info(
                "Recovery succeeded: restored to epoch %d", result.epoch_restored
            )

        return result.success

    def run(
        self,
        num_batches: int = 10,
        simulate_failure_at: int | None = None,
    ) -> dict[str, Any]:
        """Run the pipeline for a specified number of batches.

        This is the main processing loop that combines data processing,
        periodic checkpointing, failure simulation, and recovery.

        Args:
            num_batches: Number of processing batches to run.
            simulate_failure_at: If set, simulate a failure at this batch
                number to demonstrate recovery.

        Returns:
            Summary statistics of the pipeline run.
        """
        self.setup()
        stats = {
            "batches_processed": 0,
            "records_processed": 0,
            "checkpoints_completed": 0,
            "failures_detected": 0,
            "recoveries": 0,
        }

        logger.info(
            "Pipeline started: %d batches, checkpoint_interval=%.1fs",
            num_batches,
            self.config.checkpoint_interval,
        )

        batch = 0
        while batch < num_batches:
            # Check for failures
            if simulate_failure_at is not None and batch == simulate_failure_at:
                failure = FailureEvent(
                    failure_type=FailureType.WORKER_CRASH,
                    error_domain=ErrorDomain.RECOVERABLE,
                    worker_id="worker-0",
                    reason="Simulated worker crash",
                )
                stats["failures_detected"] += 1
                if self.recover(failure):
                    stats["recoveries"] += 1
                    simulate_failure_at = None  # Only simulate once
                    continue
                else:
                    logger.error("Recovery failed, stopping pipeline")
                    break

            # Process a batch of data
            records = self.process_batch()
            stats["batches_processed"] += 1
            stats["records_processed"] += len(records)

            # Check if checkpoint is needed
            if self.should_checkpoint():
                barrier = self.trigger_checkpoint()
                self.propagate_barrier(barrier)
                if self.complete_checkpoint():
                    stats["checkpoints_completed"] += 1

            batch += 1

        # Final checkpoint before shutdown
        barrier = self.trigger_checkpoint(then_stop=True)
        self.propagate_barrier(barrier)
        if self.complete_checkpoint():
            stats["checkpoints_completed"] += 1

        logger.info("Pipeline finished: %s", stats)
        return stats
