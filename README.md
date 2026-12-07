# arc-pay

Open-source simulator for ARC-Pay, a framework for safe autonomous AI purchasing agents: customer-signed spending mandates, unique agent reference IDs, human-vs-agent transaction flags, reward-aware multi-card selection, fraud detection, and continuous compliance monitoring. Synthetic data only.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24911860.svg)](https://doi.org/10.5281/zenodo.24911860)

# ARC-Pay Agent-Traffic Simulator

This repository contains the synthetic-data simulator for **"Autonomous Purchasing Agents with Guardrails and Continuous Compliance."** It evaluates ARC-Pay mechanisms for:

- customer-signed spending mandates and unique agent reference IDs;
- human-versus-agent transaction context;
- reward-aware, mandate-constrained multi-card selection;
- agent-traffic fraud detection;
- exposure, atomic ledger, drift-monitoring, and authorization-latency assurance.

All customers, merchants, cards, transactions, embeddings, threats, and measurements are synthetic. Embeddings are topic vectors with Gaussian noise and are not representations learned from real user data.

## Requirements

- Python 3.12
- NumPy
- pandas
- scikit-learn
- SciPy (including the HiGHS MILP solver)
- cryptography

The dependencies are listed in `requirements.txt`.

Install the dependencies with:

```bash
python -m pip install -r requirements.txt
```

Use `python` on Windows or the equivalent `python3` command on Unix-like systems.

## Reproduce

These commands work on Linux, macOS, and Windows. Start from empty result files because the scripts append:

```bash
python fraud_sim.py 0 30 fraud_main.jsonl
python fraud_sim.py 100 112 fraud_sens.jsonl 0.0
python selection_sim.py 0 30 sel_main.jsonl 80
python assurance_sim.py
python aggregate.py > aggregate_output.txt
```

- `fraud_main.jsonl`: 30-seed main fraud experiment (`ATT_REUSE=0.8`, the default), corresponding to Tables IV-V.
- `fraud_sens.jsonl`: 12-seed sensitivity experiment with no attacker-merchant reuse.
- `sel_main.jsonl`: 30-seed, 80-customer card-selection experiment, corresponding to Table VII.
- `assurance.json`: exposure, ledger-concurrency, control-drift, and latency measurements, corresponding to Tables VI and VIII.
- `aggregate_output.txt`: bootstrap confidence intervals and paired differences.

`aggregate.py` refuses to run if `fraud_main.jsonl` or `fraud_sens.jsonl` was generated with the wrong `att_reuse` setting. Each fraud record stores the `att_reuse` value used for that run.

On Windows PowerShell, command redirection is compatible with the same `python aggregate.py > aggregate_output.txt` form. Remove existing JSON and text result files before a clean rerun.

## Reproducibility notes

- Selection, exposure, ledger, and CCM results reproduce exactly.
- Fraud-detection values can differ by a few points between machines or library versions because histogram sums in gradient boosting are multithreaded. Set `OMP_NUM_THREADS=1` before running for the closest match; conclusions remain stable across such differences.
- Set the environment variable by platform:

  ```bash
  export OMP_NUM_THREADS=1       # Linux/macOS
  ```

  ```powershell
  $env:OMP_NUM_THREADS="1"       # Windows PowerShell
  ```

- Latency values come from a Python prototype and depend on the machine and runtime.
- All data are synthetic. Embeddings are stand-ins built from topic vectors plus Gaussian noise.

## Outputs

| File | Purpose |
| --- | --- |
| `fraud_main.jsonl` | Main fraud-detection seed results |
| `fraud_sens.jsonl` | Fraud-detection sensitivity seed results |
| `sel_main.jsonl` | Card-selection seed and customer results |
| `assurance.json` | Exposure, concurrency, drift, and latency measurements |
| `aggregate_output.txt` | Optional location for saving console aggregation results |

Each JSON Lines file contains one JSON object per seed. `aggregate_output.txt` is a sample captured report and is not generated automatically.

## Notes

- Runtime and results may vary by operating system, CPU, and solver version.
- Latency values are prototype measurements and should not be interpreted as production guarantees.
- The source includes copyright and Apache 2.0 license headers.

## Citation

If you use this simulation code or benchmark data, please cite the archived software release:

```bibtex
@software{guntakrindapalli_2026_24911860,
  author       = {Guntakrindapalli, Rajaramesh Reddy},
  title        = {ARC-Pay: Autonomous Purchasing Agents with Guardrails and Continuous Compliance},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {v1.0.0},
  doi          = {10.5281/zenodo.24911860},
  url          = {[https://doi.org/10.5281/zenodo.24911860](https://doi.org/10.5281/zenodo.24911860)}
}
```

## License

This project is licensed under the **Apache License, Version 2.0**. See the license text at <https://www.apache.org/licenses/LICENSE-2.0>.
