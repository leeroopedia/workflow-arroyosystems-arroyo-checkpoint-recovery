"""Tests for the storage provider."""

import tempfile
from pathlib import Path

import pytest

from src.storage.provider import StorageProvider


@pytest.fixture
def storage():
    with tempfile.TemporaryDirectory() as tmpdir:
        yield StorageProvider(tmpdir)


class TestStorageProvider:
    def test_put_and_get(self, storage):
        storage.put("test/file.txt", b"hello world")
        data = storage.get("test/file.txt")
        assert data == b"hello world"

    def test_get_missing_file(self, storage):
        with pytest.raises(FileNotFoundError):
            storage.get("nonexistent.txt")

    def test_put_json_and_get_json(self, storage):
        storage.put_json("data.json", {"key": "value", "num": 42})
        result = storage.get_json("data.json")
        assert result["key"] == "value"
        assert result["num"] == 42

    def test_exists(self, storage):
        assert not storage.exists("missing.txt")
        storage.put("present.txt", b"data")
        assert storage.exists("present.txt")

    def test_delete(self, storage):
        storage.put("temp.txt", b"data")
        assert storage.exists("temp.txt")
        storage.delete("temp.txt")
        assert not storage.exists("temp.txt")

    def test_delete_nonexistent(self, storage):
        # Should not raise
        storage.delete("nonexistent.txt")

    def test_list_files(self, storage):
        storage.put("a/1.txt", b"1")
        storage.put("a/2.txt", b"2")
        storage.put("b/3.txt", b"3")

        all_files = storage.list_files("")
        assert len(all_files) == 3

        a_files = storage.list_files("a")
        assert len(a_files) == 2

    def test_delete_directory(self, storage):
        storage.put("dir/a.txt", b"a")
        storage.put("dir/b.txt", b"b")
        storage.delete_directory("dir")
        assert not storage.exists("dir/a.txt")

    def test_checkpoint_path(self, storage):
        path = storage.checkpoint_path("job-1", 5)
        assert path == "job-1/checkpoints/checkpoint-0000005"

    def test_operator_path(self, storage):
        path = storage.operator_path("job-1", 5, "op-a")
        assert "operator-op-a" in path
