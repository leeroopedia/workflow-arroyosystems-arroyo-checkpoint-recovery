"""
Per-subtask state table orchestration.

The TableManager is responsible for managing all state tables within a single
operator subtask. It coordinates checkpoint operations across tables,
handles state serialization/deserialization, and provides typed access
to different state table implementations (key-value maps, windowed state).

Reference: crates/arroyo-state/src/tables/table_manager.rs
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import pyarrow as pa

from ..checkpoint.barrier import CheckpointBarrier
from ..state.parquet_backend import ParquetBackend
from ..storage.provider import StorageProvider

logger = logging.getLogger(__name__)


@dataclass
class GlobalKeyedState:
    """Simple key-value state table.

    Stores arbitrary key-value pairs that persist across checkpoints.
    Used for things like counters, accumulators, and lookup state.

    Reference: crates/arroyo-state/src/tables/global_keyed_map.rs

    Attributes:
        name: The table name.
        data: Current key-value state.
    """

    name: str
    data: dict[str, Any] = field(default_factory=dict)

    def get(self, key: str) -> Any | None:
        """Get a value by key."""
        return self.data.get(key)

    def put(self, key: str, value: Any) -> None:
        """Set a key-value pair."""
        self.data[key] = value

    def delete(self, key: str) -> None:
        """Remove a key."""
        self.data.pop(key, None)

    def to_arrow_table(self) -> pa.Table:
        """Serialize state to an Arrow table for checkpointing."""
        keys = list(self.data.keys())
        values = [str(v) for v in self.data.values()]
        return pa.table({"key": keys, "value": values})

    @classmethod
    def from_arrow_table(cls, name: str, table: pa.Table) -> GlobalKeyedState:
        """Deserialize state from an Arrow table during recovery."""
        data = {}
        keys = table.column("key").to_pylist()
        values = table.column("value").to_pylist()
        for k, v in zip(keys, values):
            data[k] = v
        return cls(name=name, data=data)


@dataclass
class ExpiringTimeKeyState:
    """Windowed state table with time-based expiration.

    Stores records keyed by (time_window, key) that automatically expire
    when the watermark advances past the window end time. Used for
    windowed aggregations, joins, and session state.

    Reference: crates/arroyo-state/src/tables/expiring_time_key_map.rs

    Attributes:
        name: The table name.
        data: Mapping of (window_end, key) -> value.
    """

    name: str
    data: dict[tuple[float, str], Any] = field(default_factory=dict)

    def get(self, window_end: float, key: str) -> Any | None:
        """Get a value by window end time and key."""
        return self.data.get((window_end, key))

    def put(self, window_end: float, key: str, value: Any) -> None:
        """Set a value for a specific window and key."""
        self.data[(window_end, key)] = value

    def expire(self, watermark: float) -> list[tuple[tuple[float, str], Any]]:
        """Remove and return entries that have expired.

        Args:
            watermark: Current watermark timestamp. Entries with
                window_end <= watermark are expired.

        Returns:
            List of ((window_end, key), value) pairs that were expired.
        """
        expired = []
        to_remove = []
        for (wend, key), value in self.data.items():
            if wend <= watermark:
                expired.append(((wend, key), value))
                to_remove.append((wend, key))
        for k in to_remove:
            del self.data[k]
        return expired

    def to_arrow_table(self) -> pa.Table:
        """Serialize state to an Arrow table for checkpointing."""
        window_ends = [k[0] for k in self.data.keys()]
        keys = [k[1] for k in self.data.keys()]
        values = [str(v) for v in self.data.values()]
        return pa.table({
            "window_end": window_ends,
            "key": keys,
            "value": values,
        })

    @classmethod
    def from_arrow_table(cls, name: str, table: pa.Table) -> ExpiringTimeKeyState:
        """Deserialize state from an Arrow table during recovery."""
        data = {}
        window_ends = table.column("window_end").to_pylist()
        keys = table.column("key").to_pylist()
        values = table.column("value").to_pylist()
        for wend, k, v in zip(window_ends, keys, values):
            data[(wend, k)] = v
        return cls(name=name, data=data)


class TableManager:
    """Manages all state tables for a single operator subtask.

    Coordinates checkpoint operations (flush and serialize all tables),
    provides typed access to state tables, and handles state restoration
    from checkpoint data during recovery.

    Attributes:
        operator_id: The operator this manager belongs to.
        subtask_index: The subtask index within the operator.
        backend: The Parquet backend for persistence.
        tables: Registered state tables by name.
        epoch: Current checkpoint epoch.
        watermark: Current watermark timestamp.
    """

    def __init__(
        self,
        operator_id: str,
        subtask_index: int,
        backend: ParquetBackend,
        job_id: str,
    ) -> None:
        self.operator_id = operator_id
        self.subtask_index = subtask_index
        self.backend = backend
        self.job_id = job_id
        self.tables: dict[str, GlobalKeyedState | ExpiringTimeKeyState] = {}
        self.epoch: int = 0
        self.watermark: float | None = None

    def register_global_keyed_state(self, name: str) -> GlobalKeyedState:
        """Register and return a new global key-value state table.

        Args:
            name: Unique name for the state table.

        Returns:
            The created state table.
        """
        table = GlobalKeyedState(name=name)
        self.tables[name] = table
        return table

    def register_expiring_time_key_state(self, name: str) -> ExpiringTimeKeyState:
        """Register and return a new expiring time-keyed state table.

        Args:
            name: Unique name for the state table.

        Returns:
            The created state table.
        """
        table = ExpiringTimeKeyState(name=name)
        self.tables[name] = table
        return table

    def get_table(self, name: str) -> GlobalKeyedState | ExpiringTimeKeyState:
        """Get a registered state table by name.

        Args:
            name: The table name.

        Returns:
            The state table.

        Raises:
            KeyError: If no table with that name is registered.
        """
        return self.tables[name]

    def checkpoint(
        self,
        barrier: CheckpointBarrier,
        watermark: float | None = None,
    ) -> dict[str, Any]:
        """Serialize all state tables for the given checkpoint epoch.

        Flushes all registered tables to Parquet files in storage and
        returns metadata describing what was written.

        Args:
            barrier: The checkpoint barrier triggering this checkpoint.
            watermark: Current watermark timestamp.

        Returns:
            Dictionary of checkpoint metadata including file paths and sizes.
        """
        self.epoch = barrier.epoch
        self.watermark = watermark
        metadata: dict[str, Any] = {
            "operator_id": self.operator_id,
            "subtask_index": self.subtask_index,
            "epoch": barrier.epoch,
            "watermark": watermark,
            "tables": {},
        }
        total_bytes = 0

        for name, table in self.tables.items():
            arrow_table = table.to_arrow_table()
            if arrow_table.num_rows == 0:
                continue

            file_path = self.backend.write_state_table(
                job_id=self.job_id,
                epoch=barrier.epoch,
                operator_id=self.operator_id,
                table_name=name,
                subtask_index=self.subtask_index,
                table=arrow_table,
            )

            file_size = len(self.backend.storage.get(file_path))
            total_bytes += file_size
            metadata["tables"][name] = {
                "file_path": file_path,
                "rows": arrow_table.num_rows,
                "bytes": file_size,
            }

        metadata["total_bytes"] = total_bytes
        logger.debug(
            "Checkpointed %s[%d] at epoch %d: %d tables, %d bytes",
            self.operator_id,
            self.subtask_index,
            barrier.epoch,
            len(metadata["tables"]),
            total_bytes,
        )
        return metadata

    def restore(self, epoch: int) -> float | None:
        """Restore all state tables from a previous checkpoint.

        Loads Parquet files from the specified epoch and rebuilds
        the in-memory state tables.

        Args:
            epoch: The checkpoint epoch to restore from.

        Returns:
            The watermark at the time of the restored checkpoint,
            or None if no watermark was recorded.
        """
        op_meta = self.backend.load_operator_checkpoint_metadata(
            self.job_id, epoch, self.operator_id
        )
        if op_meta is None:
            logger.warning(
                "No checkpoint metadata found for %s at epoch %d",
                self.operator_id,
                epoch,
            )
            return None

        watermark = op_meta.watermark
        self.epoch = epoch

        for table_name, file_paths in op_meta.table_files.items():
            for file_path in file_paths:
                # Find files for this subtask
                expected_suffix = f"-{self.subtask_index:03d}.parquet"
                if not file_path.endswith(expected_suffix):
                    continue

                arrow_table = self.backend.read_state_table(file_path)

                if table_name in self.tables:
                    existing = self.tables[table_name]
                    if isinstance(existing, GlobalKeyedState):
                        self.tables[table_name] = GlobalKeyedState.from_arrow_table(
                            table_name, arrow_table
                        )
                    elif isinstance(existing, ExpiringTimeKeyState):
                        self.tables[table_name] = ExpiringTimeKeyState.from_arrow_table(
                            table_name, arrow_table
                        )
                else:
                    # Try to infer table type from schema
                    if "window_end" in arrow_table.schema.names:
                        self.tables[table_name] = ExpiringTimeKeyState.from_arrow_table(
                            table_name, arrow_table
                        )
                    else:
                        self.tables[table_name] = GlobalKeyedState.from_arrow_table(
                            table_name, arrow_table
                        )

                logger.info(
                    "Restored table '%s' for %s[%d] from epoch %d (%d rows)",
                    table_name,
                    self.operator_id,
                    self.subtask_index,
                    epoch,
                    arrow_table.num_rows,
                )

        self.watermark = watermark
        return watermark
