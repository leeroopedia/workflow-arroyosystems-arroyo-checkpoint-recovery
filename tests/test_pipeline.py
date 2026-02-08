"""Tests for the pipeline orchestrator."""

import tempfile
import time

import pytest

from src.operators.base import Record
from src.operators.source import SourceOperator
from src.operators.transform import TransformOperator
from src.operators.sink import SinkOperator
from src.pipeline import Pipeline, PipelineConfig


def make_test_source(records_per_batch: int = 3):
    def generate(offset: int):
        records = [
            Record(
                data={"id": offset + i, "value": (offset + i) * 10},
                timestamp=time.time(),
            )
            for i in range(records_per_batch)
        ]
        return records, offset + records_per_batch
    return generate


def identity_transform(record: Record) -> list[Record]:
    return [record]


class TestPipeline:
    def test_basic_pipeline(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = PipelineConfig(
                job_id="test-basic",
                checkpoint_interval=0.1,
                storage_path=tmpdir,
            )
            pipeline = Pipeline(config)
            pipeline.add_operator(
                SourceOperator("source", generate_fn=make_test_source())
            )
            pipeline.add_operator(
                TransformOperator("transform", transform_fn=identity_transform)
            )
            pipeline.add_operator(SinkOperator("sink"))

            stats = pipeline.run(num_batches=5)
            assert stats["batches_processed"] == 5
            assert stats["records_processed"] > 0
            assert stats["checkpoints_completed"] >= 1

    def test_checkpoint_creates_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = PipelineConfig(
                job_id="test-files",
                checkpoint_interval=0.01,
                storage_path=tmpdir,
            )
            pipeline = Pipeline(config)
            pipeline.add_operator(
                SourceOperator("source", generate_fn=make_test_source())
            )
            pipeline.add_operator(SinkOperator("sink"))

            pipeline.run(num_batches=3)

            # Check that checkpoint metadata files exist
            from src.storage.provider import StorageProvider
            storage = StorageProvider(tmpdir)
            files = storage.list_files("test-files/checkpoints")
            assert len(files) > 0

    def test_pipeline_with_failure_recovery(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = PipelineConfig(
                job_id="test-recovery",
                checkpoint_interval=0.01,
                storage_path=tmpdir,
            )
            pipeline = Pipeline(config)
            pipeline.add_operator(
                SourceOperator("source", generate_fn=make_test_source())
            )
            pipeline.add_operator(
                TransformOperator("transform", transform_fn=identity_transform)
            )
            pipeline.add_operator(SinkOperator("sink"))

            stats = pipeline.run(num_batches=10, simulate_failure_at=5)
            assert stats["batches_processed"] >= 5
            assert stats["failures_detected"] == 1
            assert stats["recoveries"] == 1
