"""
Transform operators with stateful checkpoint support.

Transform operators sit in the middle of the dataflow graph, receiving
records from upstream and emitting transformed records downstream.
Stateful transforms (e.g., windowed aggregations, joins) maintain state
tables that are serialized during checkpoints and restored during recovery.

Reference: crates/arroyo-operator/src/operator.rs (ArrowOperator trait)
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable

from .base import Operator, Record
from ..checkpoint.barrier import CheckpointBarrier

logger = logging.getLogger(__name__)


class TransformOperator(Operator):
    """A stateless transform operator that applies a function to each record.

    Attributes:
        transform_fn: Function applied to each input record, returning
            zero or more output records.
    """

    def __init__(
        self,
        operator_id: str,
        transform_fn: Callable[[Record], list[Record]],
        subtask_index: int = 0,
        **kwargs: Any,
    ) -> None:
        """Initialize the transform operator.

        Args:
            operator_id: Unique identifier for this operator.
            transform_fn: Transformation function. Takes a Record and
                returns a list of output Records.
            subtask_index: The subtask index for parallel operators.
            **kwargs: Additional arguments passed to the base class.
        """
        super().__init__(operator_id, subtask_index=subtask_index, **kwargs)
        self.transform_fn = transform_fn

    def process_record(self, record: Record) -> list[Record]:
        """Apply the transform function to an input record.

        Args:
            record: The input record.

        Returns:
            Transformed output records.
        """
        return self.transform_fn(record)


class WindowAggregateOperator(Operator):
    """A windowed aggregation operator with time-based state expiration.

    Maintains an expiring time-keyed state table for windowed aggregations.
    Records are grouped by key and time window. When the watermark advances
    past a window's end time, the window is closed and results are emitted.

    Attributes:
        key_fn: Extracts the grouping key from a record.
        aggregate_fn: Combines an existing aggregate value with a new record.
        window_size: Window duration in seconds.
        emit_fn: Produces output records from a completed window.
    """

    def __init__(
        self,
        operator_id: str,
        key_fn: Callable[[Record], str],
        aggregate_fn: Callable[[Any, Record], Any],
        window_size: float,
        emit_fn: Callable[[str, float, Any], Record] | None = None,
        subtask_index: int = 0,
        **kwargs: Any,
    ) -> None:
        """Initialize the windowed aggregation operator.

        Args:
            operator_id: Unique identifier for this operator.
            key_fn: Function to extract grouping key from a record.
            aggregate_fn: Function to update aggregate state with a record.
            window_size: Duration of each time window in seconds.
            emit_fn: Optional function to produce output from closed windows.
                Receives (key, window_end, aggregate_value) and returns a Record.
            subtask_index: The subtask index for parallel operators.
            **kwargs: Additional arguments passed to the base class.
        """
        super().__init__(operator_id, subtask_index=subtask_index, **kwargs)
        self.key_fn = key_fn
        self.aggregate_fn = aggregate_fn
        self.window_size = window_size
        self.emit_fn = emit_fn
        self.watermark: float = 0.0

    def setup(self) -> None:
        """Register the windowed state table."""
        if self.table_manager:
            self.table_manager.register_expiring_time_key_state("window_state")

    def _window_end(self, event_time: float) -> float:
        """Compute the window end time for an event timestamp."""
        return (int(event_time / self.window_size) + 1) * self.window_size

    def process_record(self, record: Record) -> list[Record]:
        """Add a record to its window and emit any closed windows.

        Args:
            record: The input record.

        Returns:
            Records from any windows that closed due to watermark advancement.
        """
        key = self.key_fn(record)
        window_end = self._window_end(record.timestamp)

        if self.table_manager:
            state = self.table_manager.get_table("window_state")
            current = state.get(window_end, key)
            new_value = self.aggregate_fn(current, record)
            state.put(window_end, key, new_value)

        # Advance watermark and emit closed windows
        outputs = []
        new_watermark = record.timestamp - self.window_size
        if new_watermark > self.watermark:
            self.watermark = new_watermark
            if self.table_manager:
                state = self.table_manager.get_table("window_state")
                expired = state.expire(self.watermark)
                if self.emit_fn:
                    for (wend, k), value in expired:
                        outputs.append(self.emit_fn(k, wend, value))

        return outputs

    def handle_checkpoint(self, barrier: CheckpointBarrier) -> bool:
        """Checkpoint the windowed state.

        Args:
            barrier: The checkpoint barrier.

        Returns:
            True to proceed with the checkpoint.
        """
        logger.debug(
            "Window operator %s[%d] checkpointing (watermark=%.3f, epoch=%d)",
            self.operator_id,
            self.subtask_index,
            self.watermark,
            barrier.epoch,
        )
        return True
