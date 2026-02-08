#!/usr/bin/env python3
"""
Run a streaming pipeline with checkpoint and recovery demonstration.

This script demonstrates the full checkpoint/recovery lifecycle by running
a simulated streaming pipeline with periodic checkpointing, optional
failure injection, and automatic recovery.

Usage:
    python scripts/run_pipeline.py
    python scripts/run_pipeline.py --config config/default.yaml
    python scripts/run_pipeline.py --num-batches 30 --checkpoint-interval 3
    python scripts/run_pipeline.py --simulate-failure-at 15
    python scripts/run_pipeline.py --help
"""

import argparse
import logging
import sys
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.operators.base import Record
from src.operators.source import SourceOperator
from src.operators.transform import TransformOperator, WindowAggregateOperator
from src.operators.sink import SinkOperator, TwoPhaseCommitSink
from src.pipeline import Pipeline, PipelineConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-5s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str | None) -> dict:
    """Load configuration from a YAML file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Parsed configuration dictionary.
    """
    if config_path is None:
        return {}
    try:
        import yaml

        with open(config_path) as f:
            return yaml.safe_load(f) or {}
    except ImportError:
        logger.warning("PyYAML not installed, using default configuration")
        return {}
    except FileNotFoundError:
        logger.warning("Config file not found: %s", config_path)
        return {}


def make_source_generator(records_per_batch: int):
    """Create a source generator function.

    Simulates reading from an external data source (e.g., Kafka topic).
    Each call generates a batch of records with sequential IDs and
    timestamps.

    Args:
        records_per_batch: Number of records to generate per call.

    Returns:
        A generator function compatible with SourceOperator.
    """

    def generate(offset: int) -> tuple[list[Record], int]:
        records = []
        for i in range(records_per_batch):
            record_id = offset + i
            records.append(
                Record(
                    data={
                        "id": record_id,
                        "key": f"user-{record_id % 5}",
                        "value": record_id * 10,
                        "event": "click",
                    },
                    timestamp=time.time(),
                )
            )
        return records, offset + records_per_batch

    return generate


def make_transform_fn():
    """Create a simple transform function.

    Enriches records by adding a processed flag and computing a derived field.

    Returns:
        A transform function compatible with TransformOperator.
    """

    def transform(record: Record) -> list[Record]:
        enriched_data = dict(record.data)
        enriched_data["processed"] = True
        enriched_data["score"] = record.data.get("value", 0) * 1.5
        return [Record(data=enriched_data, timestamp=record.timestamp)]

    return transform


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file (default: uses built-in defaults)",
    )
    parser.add_argument(
        "--job-id",
        type=str,
        default="demo-pipeline-001",
        help="Unique job identifier (default: demo-pipeline-001)",
    )
    parser.add_argument(
        "--num-batches",
        type=int,
        default=20,
        help="Number of processing batches to run (default: 20)",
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
        default=5.0,
        help="Seconds between checkpoints (default: 5.0)",
    )
    parser.add_argument(
        "--storage-path",
        type=str,
        default="/tmp/arroyo_checkpoint_demo",
        help="Root path for checkpoint storage (default: /tmp/arroyo_checkpoint_demo)",
    )
    parser.add_argument(
        "--simulate-failure-at",
        type=int,
        default=None,
        help="Batch number at which to simulate a failure (default: disabled)",
    )
    parser.add_argument(
        "--enable-file-sink",
        action="store_true",
        default=False,
        help="Enable two-phase commit file sink (default: simple sink)",
    )
    parser.add_argument(
        "--file-sink-output",
        type=str,
        default="/tmp/arroyo_checkpoint_demo/output",
        help="Output directory for file sink (default: /tmp/arroyo_checkpoint_demo/output)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable debug logging",
    )
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Load config file and override with CLI args
    file_config = load_config(args.config)
    pipeline_cfg = file_config.get("pipeline", {})
    sim_cfg = file_config.get("simulation", {})
    ft_cfg = file_config.get("fault_tolerance", {})

    config = PipelineConfig(
        job_id=pipeline_cfg.get("job_id", args.job_id),
        checkpoint_interval=pipeline_cfg.get(
            "checkpoint_interval", args.checkpoint_interval
        ),
        storage_path=pipeline_cfg.get("storage_path", args.storage_path),
        heartbeat_timeout=ft_cfg.get("heartbeat_timeout", 30.0),
        max_recovery_retries=ft_cfg.get("max_recovery_retries", 3),
    )

    num_batches = sim_cfg.get("num_batches", args.num_batches)
    records_per_batch = sim_cfg.get("records_per_batch", args.records_per_batch)
    simulate_failure_at = sim_cfg.get(
        "simulate_failure_at", args.simulate_failure_at
    )
    enable_file_sink = sim_cfg.get("enable_file_sink", args.enable_file_sink)
    file_sink_output = sim_cfg.get(
        "file_sink_output_dir", args.file_sink_output
    )

    # Build the pipeline
    pipeline = Pipeline(config)

    # Source: generates records simulating Kafka consumption
    source = SourceOperator(
        operator_id="source-kafka",
        generate_fn=make_source_generator(records_per_batch),
    )
    pipeline.add_operator(source)

    # Transform: enrich records
    transform = TransformOperator(
        operator_id="transform-enrich",
        transform_fn=make_transform_fn(),
    )
    pipeline.add_operator(transform)

    # Sink: collect output
    if enable_file_sink:
        sink = TwoPhaseCommitSink(
            operator_id="sink-filesystem",
            output_dir=file_sink_output,
        )
    else:
        sink = SinkOperator(operator_id="sink-output")
    pipeline.add_operator(sink)

    # Run the pipeline
    logger.info("=" * 60)
    logger.info("Arroyo Checkpoint Recovery Demo")
    logger.info("=" * 60)
    logger.info("Job ID:              %s", config.job_id)
    logger.info("Checkpoint interval: %.1fs", config.checkpoint_interval)
    logger.info("Storage path:        %s", config.storage_path)
    logger.info("Batches:             %d", num_batches)
    logger.info("Records per batch:   %d", records_per_batch)
    logger.info("Simulate failure:    %s",
                f"batch #{simulate_failure_at}" if simulate_failure_at else "disabled")
    logger.info("File sink:           %s", "enabled" if enable_file_sink else "disabled")
    logger.info("=" * 60)

    stats = pipeline.run(
        num_batches=num_batches,
        simulate_failure_at=simulate_failure_at,
    )

    logger.info("=" * 60)
    logger.info("Pipeline Run Summary")
    logger.info("=" * 60)
    for key, value in stats.items():
        logger.info("  %-25s %s", key + ":", value)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
