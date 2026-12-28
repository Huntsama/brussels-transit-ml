# transit_delay: rolling backtest

Each fold trains on every day before it (disrupted days out), stops early on the 2 days before the test week, and is scored on the week (MAE, minutes; lower is better).

| Fold | Train days | Validation | Test week | Test rows |
|---|---|---|---|---|
| 1 | Sat 10 Oct -> Fri 18 Dec (67 days) | Sat 19 Dec, Sun 20 Dec | Mon 21 Dec -> Sun 27 Dec | 431,203 |
| 2 | Sat 10 Oct -> Fri 11 Dec (60 days) | Sat 12 Dec, Sun 13 Dec | Mon 14 Dec -> Sun 20 Dec | 428,962 |
| 3 | Sat 10 Oct -> Fri 04 Dec (53 days) | Sat 05 Dec, Sun 06 Dec | Mon 07 Dec -> Sun 13 Dec | 419,557 |
| 4 | Sat 10 Oct -> Thu 26 Nov (46 days) | Fri 27 Nov, Sat 28 Nov | Sun 29 Nov -> Sun 06 Dec | 428,140 |

| Model | fold 1 | fold 2 | fold 3 | fold 4 | mean ± std |
|---|---|---|---|---|---|
| LightGBM | 0.901 | 0.859 | 0.887 | 0.859 | 0.876 ± 0.021 |
| LightGBM without air/grid/city features | 0.906 | 0.858 | 0.887 | 0.856 | 0.877 ± 0.024 |
| Median per stop/line/hour of day | 0.991 | 0.920 | 0.939 | 0.919 | 0.942 ± 0.034 |
| Average per stop/line/hour of day | 1.001 | 0.942 | 0.961 | 0.944 | 0.962 ± 0.027 |
| Always 0 (trust the timetable) | 1.150 | 1.216 | 1.225 | 1.169 | 1.190 ± 0.036 |
| Same as one hour ago | 1.218 | 1.284 | 1.312 | 1.273 | 1.272 ± 0.039 |

LightGBM vs the best simple rule of each fold:

- fold 1: 0.901 vs 0.991 (Median per stop/line/hour of day): **9.1% better**
- fold 2: 0.859 vs 0.920 (Median per stop/line/hour of day): **6.6% better**
- fold 3: 0.887 vs 0.939 (Median per stop/line/hour of day): **5.6% better**
- fold 4: 0.859 vs 0.919 (Median per stop/line/hour of day): **6.5% better**

Mean gain 6.9% (min 5.6%, max 9.1%) over 4 folds.

**Reading it.** LightGBM beat every simple rule in all 4 folds; its edge ranges from 5.6% to 9.1%. With 4 folds, the ± is a rough spread, not a confidence interval. Later folds train on more days, so part of a difference between folds is more history, part is the week itself (holidays, disruptions). A day is flagged disrupted by comparing its median with the earlier days only, so later weeks never change it; it is still not a forecast of disruptions (it needs the whole day), and disrupted days stay in the test weeks and are scored like any other day.
