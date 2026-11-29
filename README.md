# Vibration Trend Classification and Onset Estimation

![Bounty](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)
![Rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/aahcoba8-maker/makefun-vibration-20261129/rank.svg)
![Reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/aahcoba8-maker/makefun-vibration-20261129/reward.svg)

[Leaderboard](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Classifies an irregularly sampled vibration series and estimates the onset
of any lasting or temporary change. Labels: `sustained_rise`,
`step_stable`, `spike_recovery`, `no_change`, `insufficient_data`.

## Method

All analysis runs in log10 amplitude space. Low inactive ("floor")
readings are separated from the active baseline (largest value gap, with a
step rescue so a step's pre-level is never mistaken for floor), isolated
glitches are removed, and noise is estimated from consecutive differences.
Constant / step / continuous-rise / spike models are compared by SSE; a
change is returned only when enough post-onset readings span enough days
and are actually elevated. The three insufficient-data rules (fewer than
15 active readings; active span under 14 days; tail-only departure) take
precedence. Deterministic, standard library only.

## Run

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Reads one UTF-8 JSON line per `<id>.in` (`timestamps`, `values`) and writes
one UTF-8 JSON line per `<id>.out` (`label`, `onset_time`).
