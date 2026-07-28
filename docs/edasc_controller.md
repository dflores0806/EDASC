# EDASC controller

This document fixes the phase-3 implementation before the full journal
evaluation. The default parameters are reproducible starting values. They are
not claimed to be optimal and must be varied in the later sensitivity study.

## Decision sources

EDASC combines three independent sources:

1. deterministic VPD/VWC rules;
2. a rolling multivariate anomaly detector;
3. a delayed Page-Hinkley drift detector.

Each source produces `NORMAL`, `WARNING`, or `CRITICAL`. The maximum severity is
passed to the EDASC burst/cooldown policy. Therefore, a known critical
agronomic rule still opens L2 immediately.

The `AdaptiveStatisticalController` uses the same anomaly and drift components
but disables the domain rules. It is the adaptive experimental baseline, not a
second implementation of EDASC.

## Multivariate anomaly score

The statistical vector contains the eight raw vineyard signals and two
interpretable relation signals:

- `canopy_air_delta = leafTempC - airTempC`;
- `wetness_humidity_gap = leafWetness - airRH / 100`.

After 60 warm-up samples, every signal is standardized against the previous
120 samples:

```text
z[j,t] = (x[j,t] - mean[j,t]) / max(std[j,t], scale_floor[j])
A[t]   = sqrt(mean(z[j,t]^2))
```

Scale floors prevent nearly constant variables from producing arbitrarily large
scores. The rolling reference advances continuously so a smooth nominal trend
cannot freeze an obsolete baseline.

The default warning criterion is:

- `A[t] >= 1.90` and at least two components have `|z| >= 2`; or
- the interpretable canopy/air relation has `|z| >= 2`.

The default critical criterion is:

- `A[t] >= 3.00`; or
- at least four components have `|z| >= 2`.

A warning requires five consecutive supporting samples. Critical evidence uses
a leaky counter with a threshold of four: dense evidence can tolerate an
isolated noisy sample, while sparse spikes decay. This distinction is what
allows persistent multivariate evidence to open L2 without making single
nominal outliers trigger a full burst.

## Drift detection and recalibration

Page-Hinkley alone produces false change candidates on smooth cyclic signals.
EDASC therefore separates candidate generation from confirmation:

1. the first 600 samples form a frozen nominal reference;
2. Page-Hinkley opens an online change candidate;
3. confirmation waits 120 samples;
4. the mean of the most recent 60 samples is compared with the frozen
   reference;
5. drift is confirmed only when the standardized mean shift is at least 3.0.

The default drift signals are the canopy/air relation and wind speed. A
confirmed drift:

- requests at least L1 for 120 seconds;
- records the changed signal;
- clears and rebuilds the anomaly reference for 90 samples;
- resets the drift detector so the stable new regime is not repeatedly
  reported as a fresh change.

The delay is intentional. A 90-second S2 anomaly has ended before confirmation,
whereas the S3 and S4 changes persist.

## Component switches and ablation

`EDASCController` accepts:

```python
EDASCController(
    enable_rules=True,
    enable_anomaly=True,
    enable_drift=True,
)
```

This directly supports the planned ablation:

| Variant | Rules | Anomaly | Drift |
|---|---:|---:|---:|
| Rules only | yes | no | no |
| Anomaly only | no | yes | no |
| Anomaly + drift | no | yes | yes |
| EDASC | yes | yes | yes |

Drift cannot be enabled without the anomaly standardizer because both share the
same online signal preparation.

## Logged diagnostics

Common replay logs now include:

- `rule_severity`;
- `anomaly_severity` and `anomaly_raw_severity`;
- `anomaly_score` and `anomalous_components`;
- `drift_detected`, `drift_active`, and `drift_signals`;
- `recalibrating` and `reference_size`;
- `decision_source`;
- `processing_time_ns`.

The compact adaptive metadata is also included in EDASC payload accounting.
Consequently, the traffic comparison includes the bytes introduced by the new
decision information.

## Phase-3 validation boundary

The regression suite verifies that:

- S0 produces no drift detection and only a small bounded number of alerts;
- both S2 episodes are detected and do not become drift events;
- S3 and S4 produce one drift confirmation inside their labelled intervals;
- EDASC retains rule coverage for all three S1 episodes;
- the 3,600-sample rule-based regression remains unchanged.

These checks establish implementation behavior only. Precision, recall, delay,
traffic reduction, confidence intervals, sensitivity, ablation, and
scalability remain part of the full experimental phase.
