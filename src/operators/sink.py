"""
Sink operators with two-phase commit support.

Sink operators are the terminal nodes of a dataflow graph. They write
processed results to external systems. For exactly-once semantics,
file-based sinks use a two-phase commit protocol:

Phase 1 (during checkpoint): Write data to temporary staging locations.
Phase 2 (after checkpoint confirmed): Atomically move staged files to
         their final destinations.

Reference:
  crates/arroyo-connectors/src/filesystem/sink/two_phase_committer.rs
  crates/arroyo-operator/src/operator.rs
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any

from .base import Operator, Record
from ..checkpoint.barrier import CheckpointBarrier

logger = logging.getLogger(__name__)


class SinkOperator(Operator):
    """A simple sink operator that collects output records.

    This basic sink accumulates records in memory for inspection.
    It does not support exactly-once semantics.

    Attributes:
        output: All records received by this sink.
    """

    def __init__(
        self,
        operator_id: str,
        subtask_index: int = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__(operator_id, subtask_index=subtask_index, **kwargs)
        self.output: list[Record] = []

    def process_record(self, record: Record) -> list[Record]:
        """Append the record to the output buffer.

        Args:
            record: The input record.

        Returns:
            Empty list (sinks don't emit downstream).
        """
        self.output.append(record)
        return []


class TwoPhaseCommitSink(Operator):
    """A file-based sink with exactly-once semantics via two-phase commit.

    Implements the TwoPhaseCommitter pattern from Arroyo:

    1. Records are buffered during normal processing.
    2. On checkpoint, buffered data is written to a temporary staging
       directory and ``pre_commit`` metadata is produced.
    3. After the controller confirms the checkpoint is complete, the
       ``commit`` phase moves staging files to their final locations.
    4. On recovery, any uncommitted staging files are cleaned up.

    This ensures output files only appear at their final paths after the
    checkpoint that produced them is confirmed durable.

    Attributes:
        output_dir: Base directory for final output files.
        staging_dir: Temporary directory for staged files.
        buffer: Records buffered since the last checkpoint.
        staged_files: Files written during the current checkpoint's
            pre-commit phase, awaiting commit.
    """

    def __init__(
        self,
        operator_id: str,
        output_dir: str,
        subtask_index: int = 0,
        **kwargs: Any,
    ) -> None:
        """Initialize the two-phase commit sink.

        Args:
            operator_id: Unique identifier for this operator.
            output_dir: Directory where final output files are written.
            subtask_index: The subtask index for parallel sinks.
            **kwargs: Additional arguments passed to the base class.
        """
        super().__init__(operator_id, subtask_index=subtask_index, **kwargs)
        self.output_dir = Path(output_dir)
        self.staging_dir = self.output_dir / "_staging"
        self.buffer: list[Record] = []
        self.staged_files: list[tuple[Path, Path]] = []
        self._is_committing = True

    def setup(self) -> None:
        """Create output and staging directories."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.staging_dir.mkdir(parents=True, exist_ok=True)

        if self.table_manager:
            self.table_manager.register_global_keyed_state("commit_metadata")

    def process_record(self, record: Record) -> list[Record]:
        """Buffer the record for the next checkpoint.

        Args:
            record: The input record.

        Returns:
            Empty list (sinks don't emit downstream).
        """
        self.buffer.append(record)
        return []

    def handle_checkpoint(self, barrier: CheckpointBarrier) -> bool:
        """Pre-commit phase: write buffered data to staging files.

        Writes all buffered records to a temporary file in the staging
        directory. The file will be moved to its final location during
        the commit phase.

        Args:
            barrier: The checkpoint barrier.

        Returns:
            True to proceed with the checkpoint.
        """
        if not self.buffer:
            return True

        # Write buffered records to a staging file
        staging_name = (
            f"part-{self.subtask_index:03d}-epoch-{barrier.epoch:07d}.jsonl"
        )
        staging_path = self.staging_dir / staging_name
        final_path = self.output_dir / staging_name

        with open(staging_path, "w") as f:
            for record in self.buffer:
                line = json.dumps(
                    {"data": record.data, "timestamp": record.timestamp}
                )
                f.write(line + "\n")

        self.staged_files.append((staging_path, final_path))
        file_size = staging_path.stat().st_size

        logger.info(
            "Sink %s[%d] pre-commit: staged %d records to %s (%d bytes)",
            self.operator_id,
            self.subtask_index,
            len(self.buffer),
            staging_path.name,
            file_size,
        )

        # Store pre-commit metadata in state for recovery
        if self.table_manager:
            state = self.table_manager.get_table("commit_metadata")
            state.put(
                f"epoch_{barrier.epoch}",
                json.dumps({
                    "staging": str(staging_path),
                    "final": str(final_path),
                    "records": len(self.buffer),
                }),
            )

        self.buffer.clear()
        return True

    def pre_commit_data(self) -> bytes:
        """Produce commit data to send to the controller.

        Returns:
            Serialized description of staged files awaiting commit.
        """
        staged_info = [
            {"staging": str(s), "final": str(f)} for s, f in self.staged_files
        ]
        return json.dumps(staged_info).encode("utf-8")

    def handle_commit(
        self,
        epoch: int,
        commit_data: dict[int, bytes],
    ) -> None:
        """Commit phase: move staged files to their final locations.

        Called after the checkpoint is confirmed durable. Atomically
        renames staging files to their final output paths.

        Args:
            epoch: The checkpoint epoch being committed.
            commit_data: Per-subtask commit payloads.
        """
        my_data = commit_data.get(self.subtask_index)
        if my_data is None:
            return

        staged_files = json.loads(my_data.decode("utf-8"))
        for entry in staged_files:
            staging_path = Path(entry["staging"])
            final_path = Path(entry["final"])
            if staging_path.exists():
                staging_path.rename(final_path)
                logger.info(
                    "Sink %s[%d] committed: %s -> %s",
                    self.operator_id,
                    self.subtask_index,
                    staging_path.name,
                    final_path.name,
                )

        self.staged_files.clear()

    def cleanup_staging(self) -> None:
        """Remove any uncommitted staging files.

        Called during recovery to clean up partial writes from a
        failed checkpoint.
        """
        if self.staging_dir.exists():
            for f in self.staging_dir.iterdir():
                if f.is_file():
                    f.unlink()
                    logger.debug("Cleaned up staging file: %s", f.name)
