"""
Base operator abstraction with checkpoint support.

Operators are the processing units in a streaming dataflow graph. Each
operator receives data records and checkpoint barriers from its inputs,
processes them, and emits results to its outputs. The base Operator class
defines the checkpoint integration points that all operators must support.

Reference: crates/arroyo-operator/src/operator.rs
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from ..checkpoint.barrier import CheckpointBarrier
from ..state.table_manager import TableManager

logger = logging.getLogger(__name__)


@dataclass
class Record:
    """A single data record flowing through the pipeline.

    Attributes:
        data: The record payload (key-value mapping).
        timestamp: Event time of the record (seconds since epoch).
    """

    data: dict[str, Any]
    timestamp: float


class Operator(ABC):
    """Abstract base class for all streaming operators.

    An operator has a lifecycle:
    1. ``setup()`` - Initialize state tables and resources.
    2. ``process_record()`` - Handle each incoming data record.
    3. ``handle_checkpoint()`` - Called when a checkpoint barrier arrives.
    4. ``handle_commit()`` - Called during two-phase commit (sinks only).
    5. ``close()`` - Clean up resources.

    Checkpoint integration follows Arroyo's pattern: when a barrier arrives,
    the framework calls ``handle_checkpoint()`` to let the operator flush
    any pending state, then serializes all registered state tables via the
    TableManager.

    Attributes:
        operator_id: Unique identifier for this operator.
        subtask_index: The subtask index (for parallel operators).
        table_manager: Manages state tables for this operator subtask.
        input_count: Number of input channels.
        barriers_received: Tracks barrier alignment for multi-input operators.
    """

    def __init__(
        self,
        operator_id: str,
        subtask_index: int = 0,
        table_manager: TableManager | None = None,
    ) -> None:
        self.operator_id = operator_id
        self.subtask_index = subtask_index
        self.table_manager = table_manager
        self.input_count: int = 1
        self.barriers_received: dict[int, CheckpointBarrier] = {}
        self._is_committing: bool = False

    def setup(self) -> None:
        """Initialize operator state and resources.

        Override this to register state tables, open connections, etc.
        Called once before the operator starts processing records.
        """
        pass

    @abstractmethod
    def process_record(self, record: Record) -> list[Record]:
        """Process an incoming data record.

        Args:
            record: The input record.

        Returns:
            List of output records to emit downstream. May be empty
            (filter), contain one record (map), or multiple (flatmap).
        """
        ...

    def handle_checkpoint(self, barrier: CheckpointBarrier) -> bool:
        """Handle a checkpoint barrier.

        Called when the barrier has been received from all input channels
        (after alignment). Override this to flush any pending buffers or
        in-flight state before the framework serializes state tables.

        Args:
            barrier: The checkpoint barrier.

        Returns:
            True to proceed with the checkpoint, False to skip.
            Default implementation returns True.
        """
        return True

    def handle_commit(
        self,
        epoch: int,
        commit_data: dict[int, bytes],
    ) -> None:
        """Handle the commit phase of a two-phase commit.

        Only relevant for sink operators that support exactly-once
        semantics. Called after the checkpoint is confirmed durable.

        Args:
            epoch: The checkpoint epoch being committed.
            commit_data: Per-subtask commit payload bytes.
        """
        pass

    def is_committing(self) -> bool:
        """Whether this operator participates in two-phase commit."""
        return self._is_committing

    def receive_barrier(
        self,
        input_index: int,
        barrier: CheckpointBarrier,
    ) -> bool:
        """Receive a barrier from one input channel.

        Implements barrier alignment: the operator waits until barriers
        have been received from ALL input channels before processing
        the checkpoint. Records from aligned inputs are buffered.

        Args:
            input_index: Which input channel the barrier came from.
            barrier: The checkpoint barrier.

        Returns:
            True if all inputs have now delivered their barriers
            (alignment complete), False if still waiting.
        """
        self.barriers_received[input_index] = barrier

        if len(self.barriers_received) >= self.input_count:
            self.barriers_received.clear()
            return True
        else:
            logger.debug(
                "%s[%d]: barrier alignment %d/%d for epoch %d",
                self.operator_id,
                self.subtask_index,
                len(self.barriers_received),
                self.input_count,
                barrier.epoch,
            )
            return False

    def close(self) -> None:
        """Clean up operator resources. Called during shutdown."""
        pass
