"""Tests for checkpoint state coordination."""

import pytest

from src.checkpoint.barrier import CheckpointBarrier
from src.checkpoint.checkpoint_state import CheckpointState


class TestCheckpointBarrier:
    def test_barrier_creation(self):
        barrier = CheckpointBarrier(epoch=1, min_epoch=0)
        assert barrier.epoch == 1
        assert barrier.min_epoch == 0
        assert barrier.then_stop is False

    def test_barrier_then_stop(self):
        barrier = CheckpointBarrier(epoch=5, min_epoch=2, then_stop=True)
        assert barrier.then_stop is True
        assert "STOP" in str(barrier)


class TestCheckpointState:
    def test_new_checkpoint(self):
        state = CheckpointState.new(
            job_id="test-job",
            epoch=1,
            min_epoch=0,
            operators={"op-1": 2, "op-2": 1},
        )
        assert state.epoch == 1
        assert not state.done()
        assert len(state.operator_progress) == 2

    def test_finish_subtask(self):
        state = CheckpointState.new(
            job_id="test-job",
            epoch=1,
            min_epoch=0,
            operators={"op-1": 2},
        )
        state.finish_subtask("op-1", 0, {"tables": {}}, bytes_written=100)
        assert not state.done()

        state.finish_subtask("op-1", 1, {"tables": {}}, bytes_written=200)
        assert state.done()

    def test_finish_subtask_unknown_operator(self):
        state = CheckpointState.new(
            job_id="test-job",
            epoch=1,
            min_epoch=0,
            operators={"op-1": 1},
        )
        with pytest.raises(ValueError, match="Unknown operator"):
            state.finish_subtask("op-unknown", 0, {})

    def test_commit_data_collection(self):
        state = CheckpointState.new(
            job_id="test-job",
            epoch=1,
            min_epoch=0,
            operators={"sink-1": 1},
        )
        state.finish_subtask(
            "sink-1", 0, {"tables": {}},
            commit_data=b"staged-file-info",
        )
        committing = state.committing_state()
        assert committing is not None
        assert "sink-1" in committing.commit_data

    def test_no_commit_data(self):
        state = CheckpointState.new(
            job_id="test-job",
            epoch=1,
            min_epoch=0,
            operators={"op-1": 1},
        )
        state.finish_subtask("op-1", 0, {"tables": {}})
        assert state.committing_state() is None

    def test_summary(self):
        state = CheckpointState.new(
            job_id="test-job",
            epoch=3,
            min_epoch=1,
            operators={"op-1": 2, "op-2": 1},
        )
        state.finish_subtask("op-1", 0, {}, bytes_written=50)
        summary = state.summary()
        assert summary["epoch"] == 3
        assert summary["subtasks_completed"] == 1
        assert summary["subtasks_total"] == 3
        assert summary["done"] is False
