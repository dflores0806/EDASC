# EDASC: Drift-Aware Multi-Fidelity Stream Control

Research prototype for evaluating **EDASC**, an interpretable and lightweight
stream-control approach for simulated edge-cloud environments.

EDASC (Event-Driven Adaptive Stream Control) combines deterministic
domain-informed rules, multivariate anomaly detection, drift awareness, and
controlled recalibration. The repository also includes controller-independent
event labels and a complete multi-seed experimental evaluation using a
vineyard-monitoring case study.

> **Research status:** phase 4 evaluation pipeline. The repository preserves
> the rule-based implementation and its legacy artifacts. Fixed-L2,
> periodic sampling, the rule-based baseline, the adaptive baseline, and EDASC can be
> replayed on controller-independent S0-S4 scenarios. Common metrics,
> multi-seed comparison, ablation, sensitivity, scalability, and paper-artifact
> generation are implemented. Generated figures and tables remain simulation
> results and must not be described as physical edge-device measurements.

## Motivation

Continuously transmitting every sensor sample at maximum fidelity can create
unnecessary network and cloud-processing overhead. Conversely, processing
everything at the edge may reduce observability during relevant events.

EDASC addresses this trade-off by changing the fidelity of the transmitted
stream according to event severity. It retains deterministic behavior for
known critical conditions while adding lightweight statistical adaptation for
patterns that cannot be captured reliably by fixed thresholds.

The main research questions are:

1. Can EDASC reduce transmitted traffic while preserving event detection?
2. Does EDASC improve upon rule-based control under multivariate anomalies and
   distribution drift?
3. What is the contribution of rules, anomaly detection, and drift adaptation?
4. What software overhead does the adaptive controller introduce?
5. How does the approach scale with multiple simulated streams?

## Implemented scope

| Capability | Rule-based baseline | EDASC |
|---|---|---|
| Decision mechanism | Static agronomic rules | Rules plus statistical adaptation |
| Critical-event handling | Deterministic | Deterministic safety loop retained |
| Multivariate anomalies | Not explicitly detected | Lightweight normalized anomaly score |
| Distribution drift | Not considered | Online drift detection and controlled recalibration |
| Event labels | Coupled to the simulated trace/rules | Independent injected ground truth |
| Experimental baselines | Fixed L2 | Fixed L2, periodic, rule-based, adaptive baseline, and EDASC |
| Evaluation | Traffic and mode behavior | Detection, traffic, delay, stability, overhead, and scalability |
| Interpretability | High | High, with decision-source logging |

## Multi-fidelity operation

The controller uses three fidelity levels:

| Mode | Behavior |
|---|---|
| **L0** | Low-fidelity summaries emitted at a reduced rate |
| **L1** | Raw samples and rolling features transmitted during warnings |
| **L2** | Full-fidelity burst transmission and extended logging during critical conditions |

The rule-based component maps `NORMAL`, `WARNING`, and `CRITICAL` events to
these modes and applies burst and cooldown periods to reduce oscillations.

EDASC combines three decision sources:

- **Deterministic rules:** preserve immediate and interpretable escalation for
  known critical agronomic conditions.
- **Multivariate anomaly score:** identify unusual combinations that may remain
  below individual variable thresholds.
- **Drift detector:** identify persistent distribution changes and trigger a
  controlled recalibration period.

The highest severity requested by any active component determines the target
fidelity level. Persistence, burst, and cooldown logic is then applied.

## Vineyard variables

The simulated stream contains:

- air temperature;
- relative humidity;
- solar radiation;
- wind speed;
- vapor pressure deficit (VPD);
- soil volumetric water content (VWC);
- leaf temperature;
- leaf wetness.

## Simulation and data provenance

This repository represents a **software simulation driven by a
domain-informed trace**. It does not document a physical vineyard deployment,
real edge hardware, or direct energy measurements.

Two legacy data products are currently present:

- `static/data.csv`: the source trace used by the dashboard, with 3,600 samples
  at approximately 1 Hz;
- `tools/log.csv` and `tools/paper_out/`: archived outputs from a legacy run
  containing 3,663 processed samples.

These files must not be treated as the same experimental run. The archived
results are retained for traceability, while the journal evaluation will use a
single frozen input trace and independently generated event episodes.

The existing `event` column is also retained for compatibility, but it is not a
suitable independent ground truth for evaluating false negatives. New
experiments will generate labels before any controller is executed.

## Experimental scenarios

The evaluation pipeline will generate reproducible variants of the frozen
trace using recorded random seeds:

| Scenario | Purpose |
|---|---|
| **S0 - Nominal** | Measure traffic and false alarms under normal variability |
| **S1 - Threshold events** | Inject clear events covered by deterministic rules |
| **S2 - Multivariate anomalies** | Inject abnormal combinations without necessarily crossing individual thresholds |
| **S3 - Abrupt drift** | Introduce a sudden and persistent distribution change |
| **S4 - Gradual drift** | Introduce a progressive change in means or variable relationships |

Every injected episode will include its interval, type, severity, and seed.
Ground-truth generation will remain independent of controller predictions.
See [`docs/scenario_generation.md`](docs/scenario_generation.md) for the exact
injections and labelling conventions.

## Compared strategies

All methods will process the same traces, payload definitions, and seeds:

| Strategy | Description |
|---|---|
| **Fixed L2** | Always transmit at maximum fidelity |
| **Periodic sampling** | Emit samples at a fixed interval |
| **Rule-based** | Deterministic threshold controller |
| **Adaptive baseline** | Statistical drift/anomaly adaptation without domain rules |
| **EDASC** | Deterministic rules, multivariate anomalies, and drift adaptation |

All five strategies are executable. See
[`docs/edasc_controller.md`](docs/edasc_controller.md) for the fixed
algorithm and provisional default parameters.

An ablation study will additionally compare:

- rules only;
- anomaly detection only;
- anomaly detection with drift adaptation;
- the complete hybrid controller.

## Evaluation metrics

The evaluation reports:

- transmitted bytes and messages;
- absolute and relative traffic reduction;
- precision, recall, F1 score, and false-negative rate;
- detected-event ratio at episode level;
- escalation delay, including median, p95, and p99;
- mode transitions and oscillations;
- average and p95 processing time per sample;
- peak memory usage during replay;
- scalability for multiple simulated streams.

Processing time and memory are reported as **software overhead on the machine
executing the simulation**. No claim about edge-device energy consumption will
be made from these measurements.

Detection and observation are kept separate. Fixed L2 and periodic sampling do
not raise event alerts, so precision, recall, and F1 do not apply to them. All
five strategies can still be compared through event coverage, required
fidelity, delay, and traffic. Sample-level precision, recall, and F1 are used
for bounded S1-S2 events; persistent S3-S4 drift is evaluated by episode and
delay. The frozen design is documented in
[`docs/evaluation_protocol.md`](docs/evaluation_protocol.md).

## Current repository contents

```text
.
├── app.py                    # FastAPI prototype using the extracted EDASC core
├── assets/
│   └── figures/
│       └── EDASC_architecture.svg
├── data/
│   ├── legacy/
│   │   └── vineyard_trace.csv
│   └── generated/
├── docs/
│   ├── data_provenance.md
│   ├── edasc_controller.md
│   ├── evaluation_protocol.md
│   ├── phase4_results.md
│   ├── figure_reproducibility.md
│   └── scenario_generation.md
├── edasc/
│   ├── config.py
│   ├── detectors.py
│   ├── features.py
│   ├── payload.py
│   ├── state.py
│   ├── samples.py
│   └── controllers/
│       ├── adaptive.py
│       ├── base.py
│       ├── edasc.py
│       ├── fixed.py
│       ├── periodic.py
│       └── rule_based.py
├── experiments/
│   ├── replay.py
│   ├── run_baselines.py
│   ├── metrics.py
│   ├── run_experiments.py
│   ├── run_overhead.py
│   ├── run_scalability.py
│   ├── make_artifacts.py
│   ├── make_all_artifacts.py
│   ├── make_compact_figures.py
│   └── scenarios.py
├── results/
│   ├── legacy/
│   │   ├── log.csv
│   │   └── paper_out/
│   └── edasc/
├── static/
│   ├── data.csv              # Compatibility copy for the dashboard
│   └── index.html
├── tests/
│   ├── test_baselines.py
│   ├── test_detectors.py
│   ├── test_edasc.py
│   ├── test_replay.py
│   ├── test_scenarios.py
│   └── test_rule_based.py
├── tools/
│   ├── log.csv               # Original legacy path retained
│   ├── make_artifacts.py
│   └── paper_out/
├── LICENSE
├── requirements.txt
└── README.md
```

The frozen trace and archived run are deliberately separate. See
[`docs/data_provenance.md`](docs/data_provenance.md) before interpreting or
comparing their event counts.

## Running the phase-4 evaluation

Run the paired ten-seed comparison, ablation, and one-factor sensitivity study:

```bash
python -m experiments.run_experiments --suite all
```

Run the 1/10/50/100-stream scalability experiment:

```bash
python -m experiments.run_scalability
```

Measure timing and traced Python memory in separate deterministic passes:

```bash
python -m experiments.run_overhead
```

Generate every paper table and all five reproducible experimental figures:

```bash
python -m experiments.make_all_artifacts
```

Aggregated results are written under `results/edasc/`. Per-sample logs are
not retained unless `--save-logs` is requested.

The interpreted phase-4 findings, including trade-offs and limitations, are
summarized in [`docs/phase4_results.md`](docs/phase4_results.md). Paper-ready
tables and figures are under `results/edasc/artifacts/`. The exact mapping from
manuscript figures to data and generators, including the intentionally static
architecture and dashboard assets, is documented in
[`docs/figure_reproducibility.md`](docs/figure_reproducibility.md).

## Replaying the extracted rule-based baseline

The offline replay uses the frozen 3,600-sample trace and the original fixed
configuration. It does not sleep and does not start the web application:

```bash
python -m experiments.replay
```

By default, it creates:

```text
results/edasc_baseline/
├── log.csv
└── summary.json
```

The regression suite fixes the expected behavior of this baseline:

```bash
python -m unittest discover -v
```

With the default configuration, the frozen trace produces:

| Measure | Value |
|---|---:|
| Samples | 3,600 |
| Emitted messages | 3,581 |
| Total payload bytes | 2,799,576 |
| L0 / L1 / L2 samples | 24 / 58 / 3,518 |
| Mode transitions | 4 |

These values differ from the archived 3,663-row execution. That difference is
expected and documented; the legacy artifacts are not used as ground truth or
as the reproducibility target.

## Generating the independent scenarios

Create the five S0-S4 traces for seed 42:

```bash
python -m experiments.scenarios --seeds 42
```

This writes the generated traces under `data/generated/seed_42/` and a common
`data/generated/manifest.json`. The files include `ground_truth`,
`episode_id`, `severity`, `drift_type`, `regime`, and `seed`.

Generated files are reproducible and excluded from Git. The generator itself,
its tests, and the frozen input trace are the versioned experimental source.

## Running the phase-2 baselines

Run all methods against the same input by selecting a controller:

```bash
python -m experiments.run_baselines --controller fixed-l2
python -m experiments.run_baselines --controller periodic --period-s 5
python -m experiments.run_baselines --controller rule-based
```

Results are written to `results/baselines/`. On the frozen legacy trace, the
current smoke-test values are:

| Controller | Emitted messages | Payload bytes |
|---|---:|---:|
| Fixed L2 | 3,600 | 2,829,593 |
| Periodic 5 s | 720 | 568,048 |
| Rule-based | 3,581 | 2,799,576 |

These are implementation checks, not journal results. The legacy trace remains
critical for most of its duration, so the meaningful comparison will use the
independently generated S0-S4 scenarios.

## Running the phase-3 controllers

Generate the scenarios first, then select the same trace for both the
statistical baseline and EDASC:

```bash
python -m experiments.scenarios --seeds 42
python -m experiments.run_baselines --input data/generated/seed_42/S2_multivariate_anomalies.csv --controller adaptive --output-dir results/phase3
python -m experiments.run_baselines --input data/generated/seed_42/S2_multivariate_anomalies.csv --controller edasc --output-dir results/phase3
```

The common log contains anomaly scores, rule severity, drift decisions,
decision source, recalibration state, and per-sample processing time. Run the
complete phase-3 regression suite with:

```bash
python -m unittest discover -v
```

The expected result is `Ran 33 tests` followed by `OK`. These are smoke and
regression checks, not the final multi-seed journal results.

## Running the current prototype

### Requirements

- Python 3.9 or later

Create a virtual environment and install the dependencies:

```bash
python -m venv .venv
```

Activate it on Linux or macOS:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install and run:

```bash
pip install -r requirements.txt
uvicorn app:app --reload
```

Open <http://127.0.0.1:8000> in a browser.

The current application provides:

- CSV upload and trace replay;
- runtime configuration and threshold auto-tuning;
- start, stop, and reset controls;
- live server-sent events;
- CSV log and JSON summary export;
- a browser-based monitoring dashboard.

## Reproducing the legacy artifacts

After exporting or selecting an execution log, the existing figures and LaTeX
table can be generated with:

```bash
python tools/make_artifacts.py --log tools/log.csv --out tools/paper_out
```

The legacy artifacts are preserved for comparison only. They are not results
from the current EDASC evaluation.


## Research context

This work extends the conference prototype:

> **Event-Driven Adaptive Stream Control for Edge-Cloud Environments**
> BECS 2026.

The extended study is being developed for a journal article. Its aim is not
only to reduce traffic, but to determine when deterministic rules are
sufficient, when statistical adaptation adds value, and what overhead that
adaptation introduces.

The original implementation is available at:
[dflores0806/edasc-vineyard-monitoring](https://github.com/dflores0806/edasc-vineyard-monitoring).

Citation metadata will be added when the corresponding publications are
available.

## Authors

- Daniel Flores-Martín - COMPUTAEX, Extremadura Supercomputing Center
- Francisco Díaz-Barrancas - University of Extremadura
- Pedro J. Pardo - University of Extremadura
- Javier Berrocal - University of Extremadura
- Juan M. Murillo - University of Extremadura

Contact: [daniel.flores@computaex.es](mailto:daniel.flores@computaex.es)

## License

This project is distributed under the Apache License 2.0. See
[`LICENSE`](LICENSE) for details.
