"""
Storage provider abstraction for checkpoint persistence.

Arroyo supports multiple storage backends (S3, GCS, Azure Blob, local filesystem).
This educational implementation uses the local filesystem for simplicity, but
follows the same interface patterns as the Arroyo StorageProvider.

Reference: crates/arroyo-storage/src/lib.rs
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class StorageProvider:
    """Local filesystem storage backend for checkpoint data.

    Provides a simplified version of Arroyo's StorageProvider interface,
    supporting put/get/delete/list operations on a local directory tree.

    The checkpoint storage layout mirrors Arroyo's structure::

        {base_path}/
        └── {job_id}/
            └── checkpoints/
                └── checkpoint-{epoch:07d}/
                    ├── metadata.json
                    └── operator-{operator_id}/
                        ├── metadata.json
                        └── table-{name}-{subtask:03d}.parquet

    Attributes:
        base_path: Root directory for all checkpoint data.
    """

    def __init__(self, base_path: str | Path) -> None:
        """Initialize the storage provider.

        Args:
            base_path: Root directory for checkpoint storage. Will be created
                if it does not exist.
        """
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)
        logger.info("StorageProvider initialized at %s", self.base_path)

    def _resolve(self, path: str) -> Path:
        """Resolve a relative storage path to an absolute filesystem path."""
        return self.base_path / path

    def put(self, path: str, data: bytes) -> None:
        """Write data to the given storage path.

        Args:
            path: Relative path within the storage root.
            data: Raw bytes to write.
        """
        full_path = self._resolve(path)
        full_path.parent.mkdir(parents=True, exist_ok=True)
        full_path.write_bytes(data)
        logger.debug("PUT %s (%d bytes)", path, len(data))

    def put_json(self, path: str, obj: Any) -> None:
        """Write a JSON-serializable object to the given storage path.

        Args:
            path: Relative path within the storage root.
            obj: Object to serialize as JSON.
        """
        data = json.dumps(obj, indent=2, default=str).encode("utf-8")
        self.put(path, data)

    def get(self, path: str) -> bytes:
        """Read data from the given storage path.

        Args:
            path: Relative path within the storage root.

        Returns:
            The raw bytes at that path.

        Raises:
            FileNotFoundError: If the path does not exist.
        """
        full_path = self._resolve(path)
        data = full_path.read_bytes()
        logger.debug("GET %s (%d bytes)", path, len(data))
        return data

    def get_json(self, path: str) -> Any:
        """Read and parse a JSON file from storage.

        Args:
            path: Relative path within the storage root.

        Returns:
            The parsed JSON object.

        Raises:
            FileNotFoundError: If the path does not exist.
        """
        return json.loads(self.get(path))

    def exists(self, path: str) -> bool:
        """Check whether a path exists in storage.

        Args:
            path: Relative path within the storage root.

        Returns:
            True if the path exists.
        """
        return self._resolve(path).exists()

    def delete(self, path: str) -> None:
        """Delete a file from storage.

        Args:
            path: Relative path within the storage root.

        No error is raised if the file does not exist.
        """
        full_path = self._resolve(path)
        if full_path.exists():
            full_path.unlink()
            logger.debug("DELETE %s", path)

    def delete_directory(self, path: str) -> None:
        """Recursively delete a directory from storage.

        Args:
            path: Relative directory path within the storage root.
        """
        full_path = self._resolve(path)
        if full_path.exists() and full_path.is_dir():
            shutil.rmtree(full_path)
            logger.debug("DELETE DIR %s", path)

    def list_files(self, prefix: str) -> list[str]:
        """List all files under a given prefix.

        Args:
            prefix: Relative directory prefix to search under.

        Returns:
            List of relative file paths under the prefix.
        """
        full_path = self._resolve(prefix)
        if not full_path.exists():
            return []
        files = []
        for root, _dirs, filenames in os.walk(full_path):
            for name in filenames:
                abs_path = Path(root) / name
                rel_path = str(abs_path.relative_to(self.base_path))
                files.append(rel_path)
        return sorted(files)

    def checkpoint_path(self, job_id: str, epoch: int) -> str:
        """Build the storage path prefix for a checkpoint epoch.

        Args:
            job_id: The job identifier.
            epoch: The checkpoint epoch number.

        Returns:
            The relative path prefix for this checkpoint.
        """
        return f"{job_id}/checkpoints/checkpoint-{epoch:07d}"

    def operator_path(self, job_id: str, epoch: int, operator_id: str) -> str:
        """Build the storage path prefix for an operator within a checkpoint.

        Args:
            job_id: The job identifier.
            epoch: The checkpoint epoch number.
            operator_id: The operator identifier.

        Returns:
            The relative path prefix for this operator's checkpoint data.
        """
        base = self.checkpoint_path(job_id, epoch)
        return f"{base}/operator-{operator_id}"
