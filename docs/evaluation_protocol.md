# EDASC evaluation protocol

This document freezes the phase-4 evaluation design before interpreting the
full results. It distinguishes event detection from stream observation and
prevents archived BECS outputs from being mixed with the journal experiments.

## Research questions

- **RQ1 - Traffic and observability:** does EDASC reduce transmitted traffic
  while preserving the samples needed during independently labelled events?
- **RQ2 - Adaptation:** does EDASC improve upon rule-based control under
  multivariate anomalies and abrupt or gradual distribution drift?
- **RQ3 - Components:** what is contributed by deterministic rules,
  multivariate anomaly detection, and drift adaptation?
- **RQ4 - Software overhead:** what processing time and traced Python memory
  does the controller introduce during offline replay?
- **RQ5 - Scalability:** how do the rule-based baseline and EDASC behave with 1, 10, 50, and 100
  independent simulated streams?

## Frozen inputs

The source is `data/legacy/vineyard_trace.csv`. Each experiment creates an
S0-S4 trace from that source before any controller is executed. The scenario
generator assigns the episode interval, type, severity, drift type, and random
seed. Controller output is never used to create ground truth.

The main comparison and ablation use ten paired seeds (`0` through `9`). Every
strategy therefore receives exactly the same ten versions of every scenario.
The one-factor sensitivity analysis uses the first five seeds to keep its
additional computational cost proportionate.

## Strategies

The main comparison contains:

1. **Fixed L2:** every sample is transmitted at maximum fidelity.
2. **Periodic-5:** one full sample is emitted every five seconds.
3. **Rule-based:** the deterministic rule controller.
4. **Adaptive:** anomaly and drift adaptation without domain rules.
5. **EDASC:** deterministic rules plus anomaly and drift adaptation.

Fixed L2 and Periodic-5 are acquisition policies. They do not raise
application-level event alerts. They are compared through traffic,
high-fidelity event coverage, target-fidelity attainment, and observation
delay. Precision, recall, F1, false negatives, and alert delay are reported
only for controllers that explicitly produce `WARNING` or `CRITICAL`.

## Metrics

### Detection quality

At sample level, a positive ground-truth sample belongs to a labelled bounded
event in S1 or S2. A predicted positive is a controller output of `WARNING` or
`CRITICAL`. Precision, recall, F1, and false-negative rate follow their standard
binary definitions. If a controller raises no alerts for a bounded positive
scenario, its precision and F1 are recorded as zero rather than omitted.

S3 and S4 represent persistent distribution changes, not bounded anomalies.
After a drift is detected, controlled recalibration should eventually stop the
alert. Sample-level recall would incorrectly penalize that intended behavior,
so drift is evaluated through episode detection and detection delay instead.

Episode detection requires at least one explicit alert inside the independently
labelled interval. Detection delay is measured from the first labelled sample
to the first alert inside that interval. Undetected episodes are represented by
the episode-detection rate and are not silently assigned a finite delay.

### Observation quality

A ground-truth sample is observed at high fidelity when it is emitted in L1 or
L2. The required target is L1 or higher for a warning episode and L2 for a
critical episode. This common definition applies to all five strategies.

The evaluation reports event-sample coverage, episode observation rate,
episode target-fidelity rate, and p50/p95 observation and target delays.

### Traffic and stability

Traffic comprises emitted messages and serialized payload bytes. Reductions
are paired against Fixed L2 for the same scenario and seed.

Stability metrics comprise mode transitions per hour and rapid reversals. A
rapid reversal is an A→B→A mode sequence completed within the controller
cooldown window.

### Software overhead

Per-sample processing time is measured around `controller.step` without memory
tracing. Peak memory is measured in a separate deterministic replay because
Python allocation tracing materially changes timing. It represents the traced
Python heap during a complete offline replay, including common logging and
payload-accounting code. These measurements characterize the simulation
implementation on the executing machine. They are not measurements of physical
edge-device energy, CPU utilization, or total resident memory.

## Ablation

The ablation uses the same scenarios and ten seeds:

| Variant | Rules | Anomaly | Drift |
|---|---:|---:|---:|
| Rules only | Yes | No | No |
| Anomaly only | No | Yes | No |
| Anomaly + drift | No | Yes | Yes |
| EDASC | Yes | Yes | Yes |

## Sensitivity

The default EDASC configuration is compared using one-factor-at-a-time
changes:

| Parameter | Low | Default | High |
|---|---:|---:|---:|
| Reference window | 60 | 120 | 240 |
| Warning score | 1.6 | 1.9 | 2.2 |
| Warning persistence | 3 | 5 | 7 |
| Cooldown (s) | 15 | 30 | 60 |

The sensitivity study describes robustness; it is not used to select a
post-hoc optimum on the final test results.

## Scalability

Scalability replays independent controller instances sequentially and
interleaves them sample by sample in one process. Rule-based control and EDASC are evaluated
with 1, 10, 50, and 100 streams over three repetitions. Scenario types are
assigned round-robin across streams.

Throughput uses all 3,600 samples per stream. The separate traced-heap pass uses
600 samples per stream: this fills the 120-sample anomaly reference and the
600-sample drift reference, so the controller has reached its configured
steady-state working set without needlessly tracing another 3,000 samples.

This is a software scalability experiment, not a claim of parallel hardware
deployment or real network concurrency.

## Statistical reporting

Tables report means and 95% confidence intervals across paired seeds. EDASC
is additionally compared with the rule-based and adaptive baselines using paired
mean differences and deterministic bootstrap 95% confidence intervals.
Different datasets or percentages reported by external papers will not be
treated as directly comparable experimental observations.

## Reproduction

Run the main comparison, ablation, and sensitivity:

```bash
python -m experiments.run_experiments --suite all
```

Run scalability:

```bash
python -m experiments.run_scalability
```

Run the separate three-repetition overhead benchmark:

```bash
python -m experiments.run_overhead
```

Generate paper-ready CSV, LaTeX, PDF, and PNG artifacts:

```bash
python -m experiments.make_artifacts
```
