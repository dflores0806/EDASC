# Controller-independent evaluation scenarios

The journal evaluation does not use the inherited `event` column as ground
truth. All labels are created before any controller is executed and are stored
with an episode manifest.

## Nominal base

The frozen 3,600-sample trace is retained as the temporal template. Its VPD and
VWC signals are robustly rescaled to nominal bands:

- VPD: 0.30-0.50 kPa;
- VWC: 0.250-0.268.

These ranges remain outside the published EDASC value thresholds and are
narrower than its 30-second slope thresholds. Other variables retain their
original values and temporal evolution. This construction is necessary because
the frozen legacy trace is critical for most of its duration and cannot serve
as a nominal evaluation stream.

## Scenarios

| ID | Injected condition | Episodes | Evaluation role |
|---|---|---:|---|
| S0 | No injection | 0 | False alarms and nominal traffic |
| S1 | High VPD, low VWC, combined warning | 3 | Conditions covered by static rules |
| S2 | Two coordinated non-threshold patterns | 2 | Multivariate anomaly detection |
| S3 | Persistent abrupt distribution shift | 1 | Abrupt drift onset and recalibration |
| S4 | Progressive distribution shift | 1 | Gradual drift detection |

S2 changes several non-rule variables together while keeping VPD and VWC in
their nominal bands. The first episode creates a canopy/air-temperature
decoupling. The second combines wet leaves with drying wind and no matching
humidity increase. These relationships are atypical even though the individual
raw values remain within plausible ranges. Therefore, detecting S2 cannot be
attributed to the deterministic rule thresholds.

The sine-tapered peak offsets are:

| Episode | Air temperature | RH | Leaf temperature | Solar | Wind | Leaf wetness |
|---|---:|---:|---:|---:|---:|---:|
| Hot/dry canopy | +0.4 °C | −2 pp | +3.8 °C | +20 W/m² | - | - |
| Wet/windy canopy | −0.8 °C | −5 pp | - | - | +1.2 m/s | +0.28 |

For S3, the physical shift persists until the end of the trace. The independent
event label covers the first 180 samples after onset, while `regime=post_drift`
and `drift_type=abrupt` identify the later shifted regime. This separates
detecting the change from continuously classifying the new stable regime as an
anomaly.

S3 introduces a persistent +3.2 °C leaf-temperature offset while air
temperature changes by only +0.4 °C; RH changes by −1 percentage point and wind
by +0.35 m/s. This makes the changed inter-signal relationship independently
observable without crossing the VPD/VWC rules.

For S4, the independent label covers the complete gradual transition.
Subsequent samples are marked as the stable post-drift regime.
Its final offsets are +3.8 °C for leaf temperature, +0.5 °C for air
temperature, −1.2 percentage points for RH, and +0.45 m/s for wind.

## Output columns

Each generated CSV contains the original sensor columns plus:

| Column | Meaning |
|---|---|
| `legacy_event` | Inherited label, preserved only for traceability |
| `ground_truth` | Controller-independent injected event type |
| `episode_id` | Stable event identifier such as `S2-E1` |
| `severity` | `NONE`, `WARNING`, or `CRITICAL` |
| `scenario` | S0-S4 |
| `drift_type` | `none`, `abrupt`, or `gradual` |
| `regime` | `nominal`, `transition`, or `post_drift` |
| `seed` | Random seed used for positions and injection noise |

The manifest records the start and end sample and time of every episode. For
drift, it also records the last sample affected by the shifted distribution.

## Generation

Generate one complete suite:

```bash
python -m experiments.scenarios --seeds 42
```

Generate the future multi-seed experimental set:

```bash
python -m experiments.scenarios \
  --output-dir data/generated \
  --seeds 11 22 33 44 55 66 77 88 99 110
```

Generated CSV files are intentionally ignored by Git because they are
deterministically reproducible from the frozen trace and manifest.
