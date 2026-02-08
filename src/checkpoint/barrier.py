"""
Checkpoint barrier message that flows through the dataflow graph.

In Arroyo, checkpoint barriers are injected at source operators and propagate
downstream through all operators. When an operator with multiple inputs receives
a barrier from one input, it pauses that input and waits for barriers from all
other inputs (barrier alignment). This ensures a consistent cut across the
entire dataflow, similar to the Chandy-Lamport distributed snapshot algorithm.

Reference: crates/arroyo-rpc/src/grpc/rpc.rs (CheckpointBarrier)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass(frozen=True)
class CheckpointBarrier:
    """A checkpoint barrier message that flows through the operator graph.

    Attributes:
        epoch: Monotonically increasing checkpoint epoch number.
        min_epoch: Minimum epoch that must be retained for recovery. Older
            checkpoints can be cleaned up once all operators have advanced
            past this epoch.
        timestamp: Wall-clock time when the barrier was created, in seconds
            since the Unix epoch.
        then_stop: If True, the pipeline should stop after this checkpoint
            completes. Used for graceful shutdown via checkpoint-then-stop.
    """

    epoch: int
    min_epoch: int
    timestamp: float = field(default_factory=time.time)
    then_stop: bool = False

    def __str__(self) -> str:
        stop_marker = " [STOP]" if self.then_stop else ""
        return f"Barrier(epoch={self.epoch}, min_epoch={self.min_epoch}{stop_marker})"
