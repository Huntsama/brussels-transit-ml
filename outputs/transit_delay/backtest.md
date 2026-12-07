# transit_delay: rolling backtest

Each fold trains on every day before it (disrupted days out), stops early on the 2 days before the test week, and is scored on the week (MAE, minutes; lower is better).

| Fold | Train days | Validation | Test week | Test rows |
|---|---|---|---|---|
| 1 | Sat 10 Oct -> Thu 26 Nov (46 days) | Fri 27 Nov, Sat 28 Nov | Sun 29 Nov -> Sun 06 Dec | 428,140 |
| 2 | Sat 10 Oct -> Wed 18 Nov (39 days) | Thu 19 Nov, Fri 20 Nov | Sat 21 Nov -> Sat 28 Nov | 418,676 |
| 3 | Sat 10 Oct -> Wed 11 Nov (32 days) | Thu 12 Nov, Fri 13 Nov | Sat 14 Nov -> Fri 20 Nov | 421,903 |
| 4 | Sat 10 Oct -> Wed 04 Nov (25 days) | Thu 05 Nov, Fri 06 Nov | Sat 07 Nov -> Fri 13 Nov | 426,076 |

| Model | fold 1 | fold 2 | fold 3 | fold 4 | mean ± std |
|---|---|---|---|---|---|
| LightGBM without air/grid/city features | 0.856 | 0.939 | 0.908 | 0.885 | 0.897 ± 0.035 |
| LightGBM | 0.858 | 0.942 | 0.915 | 0.892 | 0.902 ± 0.035 |
| Median per stop/line/hour of day | 0.919 | 1.002 | 0.970 | 0.955 | 0.961 ± 0.034 |
| Average per stop/line/hour of day | 0.944 | 1.020 | 0.986 | 0.968 | 0.979 ± 0.032 |
| Always 0 (trust the timetable) | 1.169 | 1.252 | 1.221 | 1.168 | 1.203 ± 0.041 |
| Same as one hour ago | 1.273 | 1.353 | 1.313 | 1.268 | 1.302 ± 0.039 |

LightGBM vs the best simple rule of each fold:

- fold 1: 0.858 vs 0.919 (Median per stop/line/hour of day): **6.6% better**
- fold 2: 0.942 vs 1.002 (Median per stop/line/hour of day): **6.0% better**
- fold 3: 0.915 vs 0.970 (Median per stop/line/hour of day): **5.6% better**
- fold 4: 0.892 vs 0.955 (Median per stop/line/hour of day): **6.7% better**

Mean gain 6.2% (min 5.6%, max 6.7%) over 4 folds.

**Reading it.** LightGBM beat every simple rule in all 4 folds; its edge ranges from 5.6% to 6.7%. With 4 folds, the ± is a rough spread, not a confidence interval. Later folds train on more days, so part of a difference between folds is more history, part is the week itself (holidays, disruptions). A day is flagged disrupted by comparing its median with the earlier days only, so later weeks never change it; it is still not a forecast of disruptions (it needs the whole day), and disrupted days stay in the test weeks and are scored like any other day.
