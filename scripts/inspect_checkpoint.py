#!/usr/bin/env python3
"""
Inspect checkpoint data stored on disk.

Reads and displays checkpoint metadata and state table contents for
debugging and understanding the checkpoint structure.

Usage:
    python scripts/inspect_checkpoint.py /tmp/arroyo_checkpoint_demo
    python scripts/inspect_checkpoint.py /tmp/arroyo_checkpoint_demo --job-id demo-pipeline-001
    python scripts/inspect_checkpoint.py /tmp/arroyo_checkpoint_demo --epoch 3
    python scripts/inspect_checkpoint.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.storage.provider import StorageProvider
from src.state.parquet_backend import ParquetBackend

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-5s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def inspect_storage(storage_path: str, job_id: str | None, epoch: int | None) -> None:
    """Inspect checkpoint data in the storage directory.

    Args:
        storage_path: Root path of the checkpoint storage.
        job_id: Optional job ID filter. If None, lists all jobs.
        epoch: Optional specific epoch to inspect.
    """
    storage = StorageProvider(storage_path)
    backend = ParquetBackend(storage)

    all_files = storage.list_files("")
    if not all_files:
        logger.info("No checkpoint data found at %s", storage_path)
        return

    # List available jobs
    jobs = set()
    for f in all_files:
        parts = f.split("/")
        if len(parts) >= 1:
            jobs.add(parts[0])

    logger.info("Found %d job(s): %s", len(jobs), ", ".join(sorted(jobs)))

    target_jobs = [job_id] if job_id else sorted(jobs)

    for jid in target_jobs:
        logger.info("\n--- Job: %s ---", jid)

        if epoch is not None:
            # Inspect specific epoch
            _inspect_epoch(backend, storage, jid, epoch)
        else:
            # Find and inspect latest checkpoint
            latest = backend.find_latest_checkpoint(jid)
            if latest:
                logger.info("Latest checkpoint: epoch %d", latest.epoch)
                _inspect_epoch(backend, storage, jid, latest.epoch)
            else:
                logger.info("No completed checkpoints found")

        # List all checkpoint epochs
        prefix = f"{jid}/checkpoints"
        chk_files = storage.list_files(prefix)
        epochs = set()
        for f in chk_files:
            parts = f.split("/")
            for p in parts:
                if p.startswith("checkpoint-"):
                    epochs.add(p.replace("checkpoint-", ""))
        if epochs:
            logger.info("Available epochs: %s", ", ".join(sorted(epochs)))


def _inspect_epoch(
    backend: ParquetBackend,
    storage: StorageProvider,
    job_id: str,
    epoch: int,
) -> None:
    """Inspect a specific checkpoint epoch.

    Args:
        backend: The Parquet backend.
        storage: The storage provider.
        job_id: The job identifier.
        epoch: The checkpoint epoch to inspect.
    """
    metadata = backend.load_checkpoint_metadata(job_id, epoch)
    if metadata is None:
        logger.info("No metadata for epoch %d", epoch)
        return

    logger.info("Checkpoint Metadata (epoch=%d):", epoch)
    logger.info("  Job ID:       %s", metadata.job_id)
    logger.info("  Min epoch:    %d", metadata.min_epoch)
    logger.info("  Total bytes:  %d", metadata.total_bytes)
    logger.info("  Operators:    %s", ", ".join(metadata.operator_ids))

    for op_id in metadata.operator_ids:
        op_meta = backend.load_operator_checkpoint_metadata(job_id, epoch, op_id)
        if op_meta is None:
            logger.info("  Operator %s: no metadata", op_id)
            continue

        logger.info("\n  Operator: %s", op_id)
        logger.info("    Subtasks:    %d", op_meta.subtask_count)
        logger.info("    Bytes:       %d", op_meta.bytes_written)
        logger.info("    Watermark:   %s", op_meta.watermark)

        for table_name, file_paths in op_meta.table_files.items():
            logger.info("    Table '%s': %d file(s)", table_name, len(file_paths))
            for fp in file_paths:
                try:
                    table = backend.read_state_table(fp)
                    logger.info("      %s (%d rows, %d cols)",
                                fp.split("/")[-1], table.num_rows,
                                table.num_columns)
                    if table.num_rows <= 10:
                        logger.info("      Data: %s", table.to_pydict())
                    else:
                        logger.info("      First 5 rows: %s",
                                    table.slice(0, 5).to_pydict())
                except Exception as e:
                    logger.warning("      Could not read %s: %s", fp, e)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "storage_path",
        type=str,
        help="Root path of checkpoint storage directory",
    )
    parser.add_argument(
        "--job-id",
        type=str,
        default=None,
        help="Filter to a specific job ID",
    )
    parser.add_argument(
        "--epoch",
        type=int,
        default=None,
        help="Inspect a specific checkpoint epoch",
    )
    args = parser.parse_args()

    inspect_storage(args.storage_path, args.job_id, args.epoch)


if __name__ == "__main__":
    main()
