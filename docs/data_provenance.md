# Data and Legacy-Artifact Provenance

## Scope

EDASC is evaluated as a software simulation driven by a domain-informed
vineyard trace. This repository does not provide evidence of a physical
vineyard deployment, real edge hardware, or energy measurements.

This document freezes the files inherited from the conference prototype
and prevents them from being interpreted as one experimental run.

## Frozen input trace

| Property | Value |
|---|---|
| Canonical path | `data/legacy/vineyard_trace.csv` |
| Compatibility copy | `static/data.csv` |
| Samples | 3,600 |
| Nominal cadence | 1 Hz |
| SHA-256 | `cac6c5f68685f730f564c6f5ea92ad6220aff8fbc6110d3315668b023ca6e01d` |

The source repository does not include the script
that originally generated or transformed this trace. Consequently, the trace
must be described as **domain-informed simulated data**, not as measurements
collected by a deployed vineyard installation.

The columns `t_s` and `seq` identify simulation time and sample order. The
remaining numeric fields represent air temperature, relative humidity, solar
radiation, wind speed, VPD, soil VWC, leaf temperature, and leaf wetness.

The inherited `event` column is retained only for compatibility. It contains
3,514 `CRITICAL`, 27 `WARNING`, and 59 `NORMAL` labels. Its construction is not
documented independently of the EDASC rules, so it must not be used as ground
truth for precision, recall, F1, or false-negative measurements.

## Archived legacy execution

| Property | Value |
|---|---|
| Canonical path | `results/legacy/log.csv` |
| Original compatibility path | `tools/log.csv` |
| Processed rows | 3,663 |
| SHA-256 | `7ddb53a9e4be86d3fd95f4f75169eb1f60e106b087d0f99303f7881d3c5b6544` |
| Summary | `results/legacy/paper_out/summary.json` |

The archived log contains 63 more rows than the frozen input trace and begins
with duplicated timestamp/sequence values. The exact input that produced it is
not present in this repository. The log and its generated figures are
therefore preserved for traceability only; they are not treated as a
reproduction target for the 3,600-sample trace.

The legacy event counts are 2,011 `NORMAL`, 943 `WARNING`, 699 `CRITICAL`, and
10 `WARMUP`. They total 3,663 samples. These are controller outputs rather than
independent event annotations.

## Reproducible baseline policy

The reproducible rule-based baseline for the journal evaluation is defined by:

1. the frozen 3,600-sample input trace;
2. the configuration recorded by the experiment;
3. the extracted deterministic controller in `edasc/controllers/rule_based.py`;
4. the offline replay implementation in `experiments/replay.py`; and
5. generated output written outside `results/legacy/`.

The offline replay deliberately removes FastAPI, browser interaction,
server-sent events, and wall-clock sleeps. It preserves the original rolling
window, warm-up, event rules, mode policy, payload construction, and L0
downsampling behavior.

## Journal-evaluation ground truth

EDASC experiments generate event episodes before any controller
is run. Each generated trace will record at least:

- `ground_truth`;
- `episode_id`;
- `scenario`;
- `drift_type`; and
- `seed`.

Those labels-not the inherited `event` column-will support detection and delay
metrics.
