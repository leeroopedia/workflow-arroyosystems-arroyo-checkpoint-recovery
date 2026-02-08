"""
Source operator that generates data and initiates checkpoint barriers.

In Arroyo, source operators are the entry points of the dataflow graph.
They read from external systems (Kafka, Kinesis, etc.) and inject
checkpoint barriers into the stream when instructed by the controller.
During recovery, sources restore their read offsets from the checkpoint.

Reference: crates/arroyo-operator/src/operator.rs (SourceOperator trait)
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable

from .base import Operator, Record
from ..checkpoint.barrier import CheckpointBarrier

logger = logging.getLogger(__name__)


class SourceOperator(Operator):
    """A source operator that produces records and handles checkpoint barriers.

    Simulates reading from an external data source with offset tracking.
    During checkpointing, the current read offset is persisted so that
    recovery can resume from the exact position.

    Attributes:
        generate_fn: Callable that produces the next batch of records.
            Receives the current offset and returns (records, new_offset).
        current_offset: Current read position in the source.
    """

    def __init__(
        self,
        operator_id: str,
        generate_fn: Callable[[int], tuple[list[Record], int]],
        subtask_index: int = 0,
        **kwargs: Any,
    ) -> None:
        """Initialize the source operator.

        Args:
            operator_id: Unique identifier for this operator.
            generate_fn: Function that generates records given the current
                offset. Returns (records, new_offset).
            subtask_index: The subtask index for parallel sources.
            **kwargs: Additional arguments passed to the base class.
        """
        super().__init__(operator_id, subtask_index=subtask_index, **kwargs)
        self.generate_fn = generate_fn
        self.current_offset: int = 0
        self.input_count = 0  # Sources have no inputs

    def setup(self) -> None:
        """Register the offset state table."""
        if self.table_manager:
            state = self.table_manager.register_global_keyed_state("source_offsets")
            state.put("offset", self.current_offset)

    def process_record(self, record: Record) -> list[Record]:
        """Sources don't receive records from upstream. Use generate() instead."""
        return []

    def generate(self) -> list[Record]:
        """Generate the next batch of records from the source.

        Returns:
            List of records produced by the source function.
        """
        records, new_offset = self.generate_fn(self.current_offset)
        self.current_offset = new_offset

        if self.table_manager:
            state = self.table_manager.get_table("source_offsets")
            state.put("offset", self.current_offset)

        return records

    def handle_checkpoint(self, barrier: CheckpointBarrier) -> bool:
        """Persist the current read offset during checkpointing.

        Args:
            barrier: The checkpoint barrier.

        Returns:
            True to proceed with the checkpoint.
        """
        logger.info(
            "Source %s[%d] checkpointing at offset %d (epoch=%d)",
            self.operator_id,
            self.subtask_index,
            self.current_offset,
            barrier.epoch,
        )
        if self.table_manager:
            state = self.table_manager.get_table("source_offsets")
            state.put("offset", self.current_offset)
        return True

    def restore_offset(self, epoch: int) -> None:
        """Restore the read offset from a checkpoint.

        Args:
            epoch: The checkpoint epoch to restore from.
        """
        if self.table_manager:
            watermark = self.table_manager.restore(epoch)
            state = self.table_manager.get_table("source_offsets")
            offset = state.get("offset")
            if offset is not None:
                self.current_offset = int(offset)
                logger.info(
                    "Source %s[%d] restored offset to %d from epoch %d",
                    self.operator_id,
                    self.subtask_index,
                    self.current_offset,
                    epoch,
                )
