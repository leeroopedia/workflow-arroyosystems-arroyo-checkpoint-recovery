"""
Parquet-based checkpoint persistence backend.

Handles serialization of operator state to Parquet files and checkpoint
metadata to JSON. In the real Arroyo implementation, metadata is stored as
protobuf and state as Arrow/Parquet. This educational version uses JSON for
metadata and Parquet (via pyarrow) for tabular state data.

Reference: crates/arroyo-state/src/parquet.rs
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ..storage.provider import StorageProvider

logger = logging.getLogger(__name__)


@dataclass
class OperatorCheckpointMetadata:
    """Metadata for a single operator's checkpoint within an epoch.

    Attributes:
        operator_id: The operator this metadata belongs to.
        epoch: The checkpoint epoch number.
        subtask_count: Number of subtasks in this operator.
        watermark: The operator's watermark at checkpoint time.
        start_time: When the operator started checkpointing.
        finish_time: When the operator finished checkpointing.
        table_files: Mapping of table_name -> list of file paths produced.
        bytes_written: Total bytes written across all subtasks.
    """

    operator_id: str
    epoch: int
    subtask_count: int
    watermark: float | None = None
    start_time: float | None = None
    finish_time: float | None = None
    table_files: dict[str, list[str]] = field(default_factory=dict)
    bytes_written: int = 0


@dataclass
class CheckpointMetadata:
    """Top-level metadata for a complete checkpoint epoch.

    Attributes:
        job_id: The job this checkpoint belongs to.
        epoch: The checkpoint epoch number.
        min_epoch: Minimum epoch to retain.
        start_time: When the checkpoint started.
        finish_time: When the checkpoint completed.
        operator_ids: List of operator IDs included in this checkpoint.
        total_bytes: Total bytes written across all operators.
    """

    job_id: str
    epoch: int
    min_epoch: int
    start_time: float = field(default_factory=time.time)
    finish_time: float | None = None
    operator_ids: list[str] = field(default_factory=list)
    total_bytes: int = 0


class ParquetBackend:
    """Checkpoint persistence backend using Parquet files and JSON metadata.

    Manages the lifecycle of checkpoint data on the storage provider:
    writing state tables as Parquet files, persisting metadata, loading
    checkpoints for recovery, and cleaning up old epochs.

    Attributes:
        storage: The underlying storage provider.
    """

    def __init__(self, storage: StorageProvider) -> None:
        """Initialize the Parquet backend.

        Args:
            storage: The storage provider to use for persistence.
        """
        self.storage = storage

    def write_state_table(
        self,
        job_id: str,
        epoch: int,
        operator_id: str,
        table_name: str,
        subtask_index: int,
        table: pa.Table,
    ) -> str:
        """Write a state table to Parquet format in storage.

        Args:
            job_id: The job identifier.
            epoch: The checkpoint epoch.
            operator_id: The operator that owns this state.
            table_name: Name of the state table.
            subtask_index: The subtask index.
            table: PyArrow Table containing the state data.

        Returns:
            The storage path where the Parquet file was written.
        """
        op_path = self.storage.operator_path(job_id, epoch, operator_id)
        file_path = f"{op_path}/table-{table_name}-{subtask_index:03d}.parquet"

        buf = pa.BufferOutputStream()
        pq.write_table(table, buf)
        data = buf.getvalue().to_pybytes()

        self.storage.put(file_path, data)
        logger.debug(
            "Wrote state table: %s (%d rows, %d bytes)",
            file_path,
            table.num_rows,
            len(data),
        )
        return file_path

    def read_state_table(self, path: str) -> pa.Table:
        """Read a state table from a Parquet file in storage.

        Args:
            path: The storage path to the Parquet file.

        Returns:
            The PyArrow Table containing the state data.
        """
        data = self.storage.get(path)
        reader = pa.BufferReader(data)
        table = pq.read_table(reader)
        logger.debug("Read state table: %s (%d rows)", path, table.num_rows)
        return table

    def write_operator_checkpoint_metadata(
        self,
        job_id: str,
        epoch: int,
        metadata: OperatorCheckpointMetadata,
    ) -> None:
        """Persist operator-level checkpoint metadata.

        Args:
            job_id: The job identifier.
            epoch: The checkpoint epoch.
            metadata: The operator checkpoint metadata to write.
        """
        op_path = self.storage.operator_path(job_id, epoch, metadata.operator_id)
        meta_path = f"{op_path}/metadata.json"
        self.storage.put_json(meta_path, asdict(metadata))
        logger.debug(
            "Wrote operator metadata: %s (epoch=%d)", metadata.operator_id, epoch
        )

    def load_operator_checkpoint_metadata(
        self,
        job_id: str,
        epoch: int,
        operator_id: str,
    ) -> OperatorCheckpointMetadata | None:
        """Load operator-level checkpoint metadata.

        Args:
            job_id: The job identifier.
            epoch: The checkpoint epoch.
            operator_id: The operator to load metadata for.

        Returns:
            The operator's checkpoint metadata, or None if not found.
        """
        op_path = self.storage.operator_path(job_id, epoch, operator_id)
        meta_path = f"{op_path}/metadata.json"
        if not self.storage.exists(meta_path):
            return None
        data = self.storage.get_json(meta_path)
        return OperatorCheckpointMetadata(**data)

    def write_checkpoint_metadata(
        self,
        job_id: str,
        metadata: CheckpointMetadata,
    ) -> None:
        """Persist top-level checkpoint metadata.

        Args:
            job_id: The job identifier.
            metadata: The checkpoint metadata to write.
        """
        chk_path = self.storage.checkpoint_path(job_id, metadata.epoch)
        meta_path = f"{chk_path}/metadata.json"
        self.storage.put_json(meta_path, asdict(metadata))
        logger.info(
            "Wrote checkpoint metadata: epoch=%d (%d bytes total)",
            metadata.epoch,
            metadata.total_bytes,
        )

    def load_checkpoint_metadata(
        self,
        job_id: str,
        epoch: int,
    ) -> CheckpointMetadata | None:
        """Load top-level checkpoint metadata.

        Args:
            job_id: The job identifier.
            epoch: The checkpoint epoch.

        Returns:
            The checkpoint metadata, or None if not found.
        """
        chk_path = self.storage.checkpoint_path(job_id, epoch)
        meta_path = f"{chk_path}/metadata.json"
        if not self.storage.exists(meta_path):
            return None
        data = self.storage.get_json(meta_path)
        return CheckpointMetadata(**data)

    def find_latest_checkpoint(self, job_id: str) -> CheckpointMetadata | None:
        """Find the most recent completed checkpoint for a job.

        Scans the checkpoint directory to find the highest epoch that
        has a valid metadata file.

        Args:
            job_id: The job identifier.

        Returns:
            The most recent checkpoint metadata, or None if no
            checkpoints exist.
        """
        prefix = f"{job_id}/checkpoints"
        files = self.storage.list_files(prefix)
        metadata_files = [f for f in files if f.endswith("/metadata.json")]

        # Filter to top-level checkpoint metadata (not operator metadata)
        checkpoint_metas = []
        for f in metadata_files:
            parts = f.split("/")
            # Pattern: {job_id}/checkpoints/checkpoint-{epoch}/metadata.json
            if len(parts) == 4 and parts[2].startswith("checkpoint-"):
                checkpoint_metas.append(f)

        if not checkpoint_metas:
            return None

        # Sort by epoch (embedded in directory name) and take the latest
        checkpoint_metas.sort()
        latest_path = checkpoint_metas[-1]

        # Extract epoch from path
        epoch_str = latest_path.split("/")[2].replace("checkpoint-", "")
        epoch = int(epoch_str)

        return self.load_checkpoint_metadata(job_id, epoch)

    def cleanup_checkpoint(
        self,
        job_id: str,
        old_min_epoch: int,
        new_min_epoch: int,
    ) -> int:
        """Clean up checkpoint data for epochs below the new minimum.

        Removes checkpoint directories for epochs between old_min_epoch
        (inclusive) and new_min_epoch (exclusive).

        Args:
            job_id: The job identifier.
            old_min_epoch: Previous minimum epoch (start of cleanup range).
            new_min_epoch: New minimum epoch (end of cleanup range, exclusive).

        Returns:
            Number of checkpoint epochs cleaned up.
        """
        cleaned = 0
        for epoch in range(old_min_epoch, new_min_epoch):
            chk_path = self.storage.checkpoint_path(job_id, epoch)
            if self.storage.exists(chk_path):
                self.storage.delete_directory(chk_path)
                cleaned += 1
                logger.debug("Cleaned up checkpoint: epoch=%d", epoch)

        if cleaned > 0:
            logger.info(
                "Cleaned up %d checkpoints (epochs %d-%d)",
                cleaned,
                old_min_epoch,
                new_min_epoch - 1,
            )
        return cleaned
