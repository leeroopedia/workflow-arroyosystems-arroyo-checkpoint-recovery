"""Tests for the state table manager."""

import tempfile

import pytest

from src.checkpoint.barrier import CheckpointBarrier
from src.state.parquet_backend import ParquetBackend
from src.state.table_manager import (
    TableManager,
    GlobalKeyedState,
    ExpiringTimeKeyState,
)
from src.storage.provider import StorageProvider


@pytest.fixture
def backend():
    with tempfile.TemporaryDirectory() as tmpdir:
        storage = StorageProvider(tmpdir)
        yield ParquetBackend(storage)


class TestGlobalKeyedState:
    def test_put_get(self):
        state = GlobalKeyedState(name="test")
        state.put("k1", "v1")
        assert state.get("k1") == "v1"
        assert state.get("missing") is None

    def test_delete(self):
        state = GlobalKeyedState(name="test")
        state.put("k1", "v1")
        state.delete("k1")
        assert state.get("k1") is None

    def test_roundtrip_arrow(self):
        state = GlobalKeyedState(name="test")
        state.put("a", "1")
        state.put("b", "2")
        table = state.to_arrow_table()
        restored = GlobalKeyedState.from_arrow_table("test", table)
        assert restored.get("a") == "1"
        assert restored.get("b") == "2"


class TestExpiringTimeKeyState:
    def test_put_get(self):
        state = ExpiringTimeKeyState(name="window")
        state.put(100.0, "k1", "v1")
        assert state.get(100.0, "k1") == "v1"

    def test_expire(self):
        state = ExpiringTimeKeyState(name="window")
        state.put(10.0, "a", "va")
        state.put(20.0, "b", "vb")
        state.put(30.0, "c", "vc")

        expired = state.expire(15.0)
        assert len(expired) == 1
        assert expired[0] == ((10.0, "a"), "va")
        assert state.get(10.0, "a") is None
        assert state.get(20.0, "b") == "vb"

    def test_roundtrip_arrow(self):
        state = ExpiringTimeKeyState(name="window")
        state.put(100.0, "k1", "v1")
        state.put(200.0, "k2", "v2")
        table = state.to_arrow_table()
        restored = ExpiringTimeKeyState.from_arrow_table("window", table)
        assert restored.get(100.0, "k1") == "v1"
        assert restored.get(200.0, "k2") == "v2"


class TestTableManager:
    def test_register_and_get(self, backend):
        tm = TableManager("op-1", 0, backend, "job-1")
        kv = tm.register_global_keyed_state("counters")
        kv.put("count", "42")
        assert tm.get_table("counters").get("count") == "42"

    def test_checkpoint_and_restore(self, backend):
        # Checkpoint
        tm = TableManager("op-1", 0, backend, "job-1")
        kv = tm.register_global_keyed_state("counters")
        kv.put("count", "42")
        kv.put("total", "100")

        barrier = CheckpointBarrier(epoch=1, min_epoch=0)
        metadata = tm.checkpoint(barrier, watermark=50.0)
        assert metadata["total_bytes"] > 0

        # Write operator metadata so restore can find it
        from src.state.parquet_backend import OperatorCheckpointMetadata
        op_meta = OperatorCheckpointMetadata(
            operator_id="op-1",
            epoch=1,
            subtask_count=1,
            watermark=50.0,
            table_files={
                "counters": [metadata["tables"]["counters"]["file_path"]]
            },
            bytes_written=metadata["total_bytes"],
        )
        backend.write_operator_checkpoint_metadata("job-1", 1, op_meta)

        # Restore into a new TableManager
        tm2 = TableManager("op-1", 0, backend, "job-1")
        tm2.register_global_keyed_state("counters")
        watermark = tm2.restore(1)
        assert watermark == 50.0
        assert tm2.get_table("counters").get("count") == "42"
        assert tm2.get_table("counters").get("total") == "100"
