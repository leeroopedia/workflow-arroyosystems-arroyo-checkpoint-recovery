"""
Worker failure detection via heartbeat monitoring.

The controller monitors worker health through periodic heartbeat messages.
When a worker fails to send heartbeats within the configured timeout, or
when a worker reports a task failure, the failure detector triggers recovery.

Reference: crates/arroyo-controller/src/job_controller/mod.rs
           (RunningJobModel::worker_timedout, RunningJobModel::task_failed)
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any

logger = logging.getLogger(__name__)


class FailureType(Enum):
    """Classification of detected failures."""

    HEARTBEAT_TIMEOUT = auto()
    TASK_FAILURE = auto()
    WORKER_CRASH = auto()


class ErrorDomain(Enum):
    """Whether a failure is recoverable or fatal."""

    RECOVERABLE = auto()
    FATAL = auto()


@dataclass
class FailureEvent:
    """Describes a detected failure.

    Attributes:
        failure_type: The kind of failure detected.
        error_domain: Whether the failure is recoverable.
        worker_id: The worker that failed.
        operator_id: The operator affected (if applicable).
        subtask_index: The subtask affected (if applicable).
        reason: Human-readable description of the failure.
        timestamp: When the failure was detected.
    """

    failure_type: FailureType
    error_domain: ErrorDomain
    worker_id: str
    operator_id: str | None = None
    subtask_index: int | None = None
    reason: str = ""
    timestamp: float = field(default_factory=time.time)


@dataclass
class WorkerStatus:
    """Health status for a single worker.

    Attributes:
        worker_id: Unique worker identifier.
        last_heartbeat: Timestamp of the last received heartbeat.
        is_running: Whether the worker is expected to be running.
        task_assignments: List of (operator_id, subtask_index) assigned.
    """

    worker_id: str
    last_heartbeat: float = field(default_factory=time.time)
    is_running: bool = True
    task_assignments: list[tuple[str, int]] = field(default_factory=list)


class FailureDetector:
    """Monitors worker health and detects failures.

    Implements heartbeat-based failure detection similar to Arroyo's
    controller. Workers must send heartbeats at regular intervals.
    If a heartbeat is not received within the timeout period, the
    worker is considered failed.

    Attributes:
        heartbeat_timeout: Maximum time (seconds) between heartbeats
            before a worker is considered failed.
        workers: Currently tracked workers.
        failure_history: Record of all detected failures.
    """

    def __init__(self, heartbeat_timeout: float = 30.0) -> None:
        """Initialize the failure detector.

        Args:
            heartbeat_timeout: Seconds without a heartbeat before a
                worker is considered failed. In Arroyo, this is
                configured via ``config().pipeline.worker_heartbeat_timeout``.
        """
        self.heartbeat_timeout = heartbeat_timeout
        self.workers: dict[str, WorkerStatus] = {}
        self.failure_history: list[FailureEvent] = []

    def register_worker(
        self,
        worker_id: str,
        task_assignments: list[tuple[str, int]] | None = None,
    ) -> None:
        """Register a worker for health monitoring.

        Args:
            worker_id: Unique identifier for the worker.
            task_assignments: Optional list of (operator_id, subtask_index)
                pairs assigned to this worker.
        """
        self.workers[worker_id] = WorkerStatus(
            worker_id=worker_id,
            task_assignments=task_assignments or [],
        )
        logger.debug("Registered worker %s for monitoring", worker_id)

    def receive_heartbeat(self, worker_id: str) -> None:
        """Record a heartbeat from a worker.

        Args:
            worker_id: The worker sending the heartbeat.
        """
        if worker_id in self.workers:
            self.workers[worker_id].last_heartbeat = time.time()

    def report_task_failure(
        self,
        worker_id: str,
        operator_id: str,
        subtask_index: int,
        reason: str,
        is_fatal: bool = False,
    ) -> FailureEvent:
        """Report a task-level failure.

        Args:
            worker_id: The worker where the task failed.
            operator_id: The failed operator.
            subtask_index: The failed subtask index.
            reason: Description of the failure.
            is_fatal: Whether this failure is non-recoverable.

        Returns:
            The created FailureEvent.
        """
        domain = ErrorDomain.FATAL if is_fatal else ErrorDomain.RECOVERABLE
        event = FailureEvent(
            failure_type=FailureType.TASK_FAILURE,
            error_domain=domain,
            worker_id=worker_id,
            operator_id=operator_id,
            subtask_index=subtask_index,
            reason=reason,
        )
        self.failure_history.append(event)
        logger.warning(
            "Task failure detected: worker=%s operator=%s subtask=%d reason=%s",
            worker_id,
            operator_id,
            subtask_index,
            reason,
        )
        return event

    def check_for_failures(self) -> list[FailureEvent]:
        """Check all workers for heartbeat timeouts.

        Scans all registered workers and creates failure events for
        any that have exceeded the heartbeat timeout.

        Returns:
            List of newly detected failure events.
        """
        now = time.time()
        new_failures = []

        for worker_id, status in self.workers.items():
            if not status.is_running:
                continue

            elapsed = now - status.last_heartbeat
            if elapsed > self.heartbeat_timeout:
                event = FailureEvent(
                    failure_type=FailureType.HEARTBEAT_TIMEOUT,
                    error_domain=ErrorDomain.RECOVERABLE,
                    worker_id=worker_id,
                    reason=f"No heartbeat for {elapsed:.1f}s (timeout={self.heartbeat_timeout}s)",
                )
                new_failures.append(event)
                self.failure_history.append(event)
                status.is_running = False
                logger.warning(
                    "Heartbeat timeout: worker=%s (%.1fs without heartbeat)",
                    worker_id,
                    elapsed,
                )

        return new_failures

    def remove_worker(self, worker_id: str) -> None:
        """Stop monitoring a worker.

        Args:
            worker_id: The worker to remove.
        """
        self.workers.pop(worker_id, None)

    def clear(self) -> None:
        """Remove all tracked workers."""
        self.workers.clear()
