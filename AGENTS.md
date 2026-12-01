# AGENTS.md

Project context and conventions for coding agents working in `data-freshness-iot`.

## Project Overview
Discrete-event simulator (`Python 3` + `heapq`) for studying **Age of Information (AoI)** / data freshness in a multi-node IoT network with a shared gateway queue, constrained/lossy link, retransmissions, and central server. See [ASSIGNMENT.md](ASSIGNMENT.md) for the full specification.

## Architecture & Key Abstractions
- `src/models.py`: Data structures (`EventType`, `Event`, `Message`, `NodeConfig`, `SimConfig`).
- `src/interfaces.py`: Strategy interfaces:
  - `QueuePolicy` (`enqueue`, `select_next`) — gateway buffer admission & transmission selection.
  - `ServerPolicy` (`on_receive`, `latest_sampling_times`) — server acceptance & state tracking.
- `src/policies.py`: Concrete policy implementations (`FIFOPolicy`, `SequenceGatedServerPolicy`).
- `src/simulator.py`: `heapq`-based discrete-event `Simulator` supporting `run()`, `step()`, `run_until()`, and online state control (`set_link_up`).
- `src/reporting.py`: Exact continuous-time AoI metrics (mean & P95), per-node/overall `SimulationReport` aggregation, and `pandas` CSV/JSON/text export.
- `src/cli.py`: CLI & interactive stepping shell (`QUEUE_POLICIES` and `SERVER_POLICIES` registries).

## Common Commands
Use the project virtual environment (`.venv`):
- **Run all tests:** `.venv/bin/python -m unittest discover -s tests -v`
- **Run CLI (batch):** `.venv/bin/python src/cli.py --duration 10 --capacity 2`
- **Run CLI (interactive):** `.venv/bin/python src/cli.py -i`

## Conventions & Invariants
1. **Strategy decoupling:** New queue or server behaviors must implement `QueuePolicy` or `ServerPolicy` in `src/interfaces.py` and be registered in `src/cli.py` (`QUEUE_POLICIES` / `SERVER_POLICIES`), without hardcoding policy branches inside `Simulator`.
2. **Reproducibility:** All policies compared on a scenario must share the same `SimConfig` (data sequence, link capacity, retransmission budget, and `seed`).
3. **Model scope:** Capacity, transmission time, loss rates, and energy values are abstract scenario parameters—never present them as real-world radio specifications.
4. **Server duplicate handling:** Duplicate or out-of-order messages must be logged as duplicates and ACKed, but must **never** roll back `latest_sampling_times` / AoI.
5. **Direct script execution:** Keep the `__package__` / `sys.path` guard at the top of `src/cli.py` so both `python src/cli.py` and `python -m src.cli` work.
6. **Dependencies:** Only `pandas` and `matplotlib` are in `requirements.txt` (beyond Python 3.9+ stdlib).
