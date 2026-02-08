# Arroyo Checkpoint Recovery

> Educational Python implementation of Arroyo's distributed checkpoint and recovery system for fault-tolerant stream processing.

## Overview

### What is this?

This project is a standalone Python simulation of [Arroyo's](https://github.com/ArroyoSystems/arroyo) checkpoint-based fault tolerance mechanism. Arroyo is a distributed SQL streaming engine, and its checkpoint system ensures that stateful streaming pipelines can recover from failures without losing data or producing duplicates.

### Why use this?

Distributed checkpointing is a fundamental technique in stream processing systems (Flink, Spark Structured Streaming, Arroyo). Understanding how it works requires navigating complex Rust codebases with gRPC coordination, async runtimes, and distributed state. This project distills those concepts into readable Python code you can run, modify, and debug locally.

### When to use this?

Use this project if you want to:

- Understand how distributed checkpoint barriers work (Chandy-Lamport algorithm variant)
- See how operator state is serialized to Parquet and restored on failure
- Learn the two-phase commit protocol for exactly-once file sinks
- Experiment with failure injection and automatic recovery

**Example use cases:**
- Learning how Arroyo's checkpoint system works before contributing to the Rust codebase
- Teaching distributed systems concepts with a runnable example
- Prototyping checkpoint strategies for a custom stream processor

---

## Quick Start

### Prerequisites

- Python 3.10+
- pip

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-arroyosystems-arroyo-checkpoint-recovery.git
cd workflow-arroyosystems-arroyo-checkpoint-recovery
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run the pipeline with periodic checkpointing
python scripts/run_pipeline.py

# Run with a simulated failure and automatic recovery
python scripts/simulate_recovery.py

# Inspect checkpoint data on disk
python scripts/inspect_checkpoint.py /tmp/arroyo_checkpoint_demo
```

---

## Project Structure

```
workflow-arroyosystems-arroyo-checkpoint-recovery/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Pipeline configuration
├── src/
│   ├── __init__.py
│   ├── pipeline.py               # Pipeline orchestrator (JobController equivalent)
│   ├── checkpoint/
│   │   ├── __init__.py
│   │   ├── barrier.py            # CheckpointBarrier message
│   │   └── checkpoint_state.py   # Distributed checkpoint coordination
│   ├── state/
│   │   ├── __init__.py
│   │   ├── committing_state.py   # Two-phase commit tracking
│   │   ├── parquet_backend.py    # Parquet persistence backend
│   │   └── table_manager.py      # Per-subtask state table orchestration
│   ├── storage/
│   │   ├── __init__.py
│   │   └── provider.py           # Storage abstraction (local filesystem)
│   ├── operators/
│   │   ├── __init__.py
│   │   ├── base.py               # Operator base class with barrier alignment
│   │   ├── source.py             # Source operator with offset tracking
│   │   ├── transform.py          # Stateless and windowed transforms
│   │   └── sink.py               # Simple sink and two-phase commit sink
│   └── recovery/
│       ├── __init__.py
│       ├── failure_detector.py   # Heartbeat-based failure detection
│       └── state_restorer.py     # Checkpoint restoration coordinator
├── scripts/
│   ├── run_pipeline.py           # Main entry point
│   ├── simulate_recovery.py      # Failure injection demo
│   └── inspect_checkpoint.py     # Checkpoint data inspector
└── tests/
    ├── __init__.py
    ├── test_checkpoint_state.py
    ├── test_storage.py
    ├── test_table_manager.py
    └── test_pipeline.py
```

**Why this structure?** The layout mirrors the architecture of the original Arroyo Rust codebase while adapting to Python conventions. Checkpoint coordination, state management, storage, operators, and recovery are separated into distinct packages, matching Arroyo's crate boundaries (`arroyo-state`, `arroyo-operator`, `arroyo-storage`, `arroyo-controller`). Scripts serve as entry points that wire everything together.

---

## Configuration

Configuration is loaded from `config/default.yaml` or overridden via CLI flags.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `pipeline.job_id` | Unique job identifier | `demo-pipeline-001` |
| `pipeline.checkpoint_interval` | Seconds between checkpoints | `5.0` |
| `pipeline.storage_path` | Root path for checkpoint storage | `/tmp/arroyo_checkpoint_demo` |
| `fault_tolerance.heartbeat_timeout` | Seconds before a worker is considered failed | `30.0` |
| `fault_tolerance.max_recovery_retries` | Maximum recovery attempts | `3` |
| `simulation.num_batches` | Number of processing batches | `20` |
| `simulation.simulate_failure_at` | Batch number to inject failure | `null` |
| `simulation.enable_file_sink` | Use two-phase commit file sink | `true` |

---

## Detailed Usage

### Step-by-Step Guide

The checkpoint/recovery workflow has 7 steps, each implemented as a distinct component:

#### Step 1: Checkpoint Trigger

The pipeline's `should_checkpoint()` method checks if the configured interval has elapsed. When it's time, `trigger_checkpoint()` creates a `CheckpointBarrier` and a `CheckpointState` to track operator completions.

```python
from src.pipeline import Pipeline, PipelineConfig

pipeline = Pipeline(PipelineConfig(checkpoint_interval=5.0))
# ... add operators ...
if pipeline.should_checkpoint():
    barrier = pipeline.trigger_checkpoint()
```

#### Step 2: Barrier Propagation

`propagate_barrier()` sends the barrier through all operators. Multi-input operators implement barrier alignment, waiting for barriers from all inputs before proceeding.

```python
pipeline.propagate_barrier(barrier)
```

#### Step 3: State Serialization

Each operator's `TableManager` serializes its state tables to Parquet files in storage. This happens automatically during barrier propagation.

#### Step 4: Checkpoint Completion

`complete_checkpoint()` checks if all operators have reported, writes metadata, and handles cleanup of old checkpoints.

```python
if pipeline.complete_checkpoint():
    print("Checkpoint complete!")
```

#### Step 5: Two-Phase Commit

For `TwoPhaseCommitSink` operators, commit data is collected during checkpointing and finalized after checkpoint completion. Staged files are atomically moved to their final locations.

#### Step 6: Failure Detection

The `FailureDetector` monitors worker heartbeats. Failures are reported as `FailureEvent` objects with a type (heartbeat timeout, task failure, crash) and an error domain (recoverable or fatal).

#### Step 7: State Restoration

The `StateRestorer` loads the latest checkpoint metadata, restores operator state tables from Parquet files, and resets source offsets. Processing resumes from the last consistent snapshot.

```python
from src.recovery.failure_detector import FailureEvent, FailureType, ErrorDomain

failure = FailureEvent(
    failure_type=FailureType.WORKER_CRASH,
    error_domain=ErrorDomain.RECOVERABLE,
    worker_id="worker-0",
    reason="OOM",
)
pipeline.recover(failure)
```

### Advanced Options

```bash
# Use verbose logging
python scripts/run_pipeline.py --verbose

# Custom checkpoint interval
python scripts/run_pipeline.py --checkpoint-interval 2.0

# Enable two-phase commit file sink
python scripts/run_pipeline.py --enable-file-sink --file-sink-output /tmp/output

# Full recovery simulation with custom parameters
python scripts/simulate_recovery.py \
    --failure-batch 10 \
    --num-batches 25 \
    --records-per-batch 10 \
    --checkpoint-interval 1.0 \
    --file-sink \
    --verbose
```

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

The project uses type hints throughout and follows standard Python conventions. All public functions include docstrings with Args/Returns sections.

---

## How This Maps to Arroyo's Codebase

| This Project | Arroyo Crate | Key File |
|---|---|---|
| `src/checkpoint/checkpoint_state.py` | `arroyo-state` | `checkpoint_state.rs` |
| `src/checkpoint/barrier.py` | `arroyo-rpc` | `grpc/rpc.rs` (CheckpointBarrier) |
| `src/state/table_manager.py` | `arroyo-state` | `tables/table_manager.rs` |
| `src/state/parquet_backend.py` | `arroyo-state` | `parquet.rs` |
| `src/state/committing_state.py` | `arroyo-state` | `committing_state.rs` |
| `src/storage/provider.py` | `arroyo-storage` | `lib.rs` |
| `src/operators/base.py` | `arroyo-operator` | `operator.rs` |
| `src/operators/sink.py` | `arroyo-connectors` | `filesystem/sink/two_phase_committer.rs` |
| `src/recovery/failure_detector.py` | `arroyo-controller` | `job_controller/mod.rs` |
| `src/recovery/state_restorer.py` | `arroyo-controller` | `states/recovering.rs` |
| `src/pipeline.py` | `arroyo-controller` | `states/running.rs`, `job_controller/mod.rs` |

---

## References

- [Arroyo GitHub Repository](https://github.com/ArroyoSystems/arroyo) - The original Rust streaming engine
- [Arroyo Documentation](https://doc.arroyo.dev) - Official docs
- [Chandy-Lamport Algorithm](https://en.wikipedia.org/wiki/Chandy%E2%80%93Lamport_algorithm) - The distributed snapshot algorithm that checkpoint barriers are based on

---

## License

This project is provided for educational purposes. The original Arroyo source code is licensed under the [Apache License 2.0](https://github.com/ArroyoSystems/arroyo/blob/master/LICENSE).
