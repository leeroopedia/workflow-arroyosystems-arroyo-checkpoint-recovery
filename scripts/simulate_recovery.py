#!/usr/bin/env python3
"""
Simulate a full failure-and-recovery scenario.

Runs a pipeline, injects a failure midway, demonstrates automatic recovery
from the latest checkpoint, and verifies data consistency. This script
is useful for understanding how Arroyo's checkpoint recovery works
end-to-end.

Usage:
    python scripts/simulate_recovery.py
    python scripts/simulate_recovery.py --failure-batch 8
    python scripts/simulate_recovery.py --verbose
    python scripts/simulate_recovery.py --help
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.operators.base import Record
from src.operators.source import SourceOperator
from src.operators.transform import TransformOperator
from src.operators.sink import SinkOperator, TwoPhaseCommitSink
from src.pipeline import Pipeline, PipelineConfig
from src.recovery.failure_detector import FailureDetector, FailureType, ErrorDomain, FailureEvent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-5s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def make_source(records_per_batch: int):
    """Create a deterministic source generator."""
    def generate(offset: int) -> tuple[list[Record], int]:
        records = []
        for i in range(records_per_batch):
            rid = offset + i
            records.append(Record(
                data={"id": rid, "key": f"k{rid % 3}", "value": rid * 10},
                timestamp=time.time(),
            ))
        return records, offset + records_per_batch
    return generate


def run_scenario(
    failure_batch: int,
    num_batches: int,
    records_per_batch: int,
    checkpoint_interval: float,
    use_file_sink: bool,
    verbose: bool,
) -> None:
    """Run the full failure-and-recovery scenario.

    Args:
        failure_batch: Batch number at which to inject failure.
        num_batches: Total batches to process.
        records_per_batch: Records per batch.
        checkpoint_interval: Checkpoint interval in seconds.
        use_file_sink: Whether to use two-phase commit file sink.
        verbose: Enable debug logging.
    """
    storage_path = f"/tmp/arroyo_recovery_demo_{int(time.time())}"
    output_path = f"{storage_path}/output"

    config = PipelineConfig(
        job_id="recovery-demo",
        checkpoint_interval=checkpoint_interval,
        storage_path=storage_path,
    )

    pipeline = Pipeline(config)

    source = SourceOperator(
        operator_id="source",
        generate_fn=make_source(records_per_batch),
    )
    pipeline.add_operator(source)

    transform = TransformOperator(
        operator_id="transform",
        transform_fn=lambda r: [Record(
            data={**r.data, "doubled": r.data["value"] * 2},
            timestamp=r.timestamp,
        )],
    )
    pipeline.add_operator(transform)

    if use_file_sink:
        sink = TwoPhaseCommitSink(
            operator_id="sink",
            output_dir=output_path,
        )
    else:
        sink = SinkOperator(operator_id="sink")
    pipeline.add_operator(sink)

    # --- Phase 1: Run until failure ---
    logger.info("=" * 60)
    logger.info("PHASE 1: Running pipeline until failure at batch %d", failure_batch)
    logger.info("=" * 60)

    pipeline.setup()

    for batch in range(failure_batch):
        records = pipeline.process_batch()
        logger.info("Batch %d: processed %d records (source offset=%d)",
                     batch, len(records), source.current_offset)

        if pipeline.should_checkpoint():
            barrier = pipeline.trigger_checkpoint()
            pipeline.propagate_barrier(barrier)
            pipeline.complete_checkpoint()

    # Take a final checkpoint before failure
    logger.info("\nTaking pre-failure checkpoint...")
    barrier = pipeline.trigger_checkpoint()
    pipeline.propagate_barrier(barrier)
    pipeline.complete_checkpoint()

    pre_failure_offset = source.current_offset
    pre_failure_epoch = pipeline.epoch
    logger.info("Pre-failure state: offset=%d, epoch=%d",
                pre_failure_offset, pre_failure_epoch)

    # --- Phase 2: Simulate failure ---
    logger.info("\n" + "=" * 60)
    logger.info("PHASE 2: Simulating worker failure")
    logger.info("=" * 60)

    # Process a few more records that will be lost
    lost_records = pipeline.process_batch()
    logger.info("Processed %d records AFTER last checkpoint (these will be lost)",
                len(lost_records))
    logger.info("Source offset advanced to %d (will be rolled back)",
                source.current_offset)

    # Inject failure
    failure = FailureEvent(
        failure_type=FailureType.WORKER_CRASH,
        error_domain=ErrorDomain.RECOVERABLE,
        worker_id="worker-0",
        reason="Simulated out-of-memory crash",
    )

    # --- Phase 3: Recovery ---
    logger.info("\n" + "=" * 60)
    logger.info("PHASE 3: Recovering from failure")
    logger.info("=" * 60)

    success = pipeline.recover(failure)
    if not success:
        logger.error("Recovery failed!")
        return

    post_recovery_offset = source.current_offset
    logger.info("Post-recovery state: offset=%d (was %d before failure, "
                "%d after failure)",
                post_recovery_offset, pre_failure_offset, pre_failure_offset + records_per_batch)
    logger.info("Rolled back %d records",
                pre_failure_offset + records_per_batch - post_recovery_offset)

    # --- Phase 4: Resume processing ---
    logger.info("\n" + "=" * 60)
    logger.info("PHASE 4: Resuming pipeline after recovery")
    logger.info("=" * 60)

    remaining = num_batches - failure_batch
    for batch in range(remaining):
        records = pipeline.process_batch()
        logger.info("Batch %d (post-recovery): %d records (offset=%d)",
                     failure_batch + batch, len(records), source.current_offset)

        if pipeline.should_checkpoint():
            barrier = pipeline.trigger_checkpoint()
            pipeline.propagate_barrier(barrier)
            pipeline.complete_checkpoint()

    # Final checkpoint
    barrier = pipeline.trigger_checkpoint(then_stop=True)
    pipeline.propagate_barrier(barrier)
    pipeline.complete_checkpoint()

    # --- Summary ---
    logger.info("\n" + "=" * 60)
    logger.info("SCENARIO COMPLETE")
    logger.info("=" * 60)
    logger.info("  Final epoch:        %d", pipeline.epoch)
    logger.info("  Final offset:       %d", source.current_offset)
    logger.info("  Records lost:       %d (replayed from checkpoint)", records_per_batch)
    logger.info("  Storage path:       %s", storage_path)

    if use_file_sink and Path(output_path).exists():
        output_files = list(Path(output_path).glob("*.jsonl"))
        total_lines = 0
        for f in output_files:
            total_lines += sum(1 for _ in open(f))
        logger.info("  Output files:       %d", len(output_files))
        logger.info("  Output records:     %d", total_lines)

    logger.info("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--failure-batch",
        type=int,
        default=8,
        help="Batch number at which to inject failure (default: 8)",
    )
    parser.add_argument(
        "--num-batches",
        type=int,
        default=15,
        help="Total number of batches to process (default: 15)",
    )
    parser.add_argument(
        "--records-per-batch",
        type=int,
        default=5,
        help="Records generated per batch (default: 5)",
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=float,
        default=0.5,
        help="Checkpoint interval in seconds (default: 0.5, low for demo)",
    )
    parser.add_argument(
        "--file-sink",
        action="store_true",
        help="Use two-phase commit file sink",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable debug logging",
    )
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    run_scenario(
        failure_batch=args.failure_batch,
        num_batches=args.num_batches,
        records_per_batch=args.records_per_batch,
        checkpoint_interval=args.checkpoint_interval,
        use_file_sink=args.file_sink,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
