# transit_delay: rolling backtest

Each fold trains on every day before it (disrupted days out), stops early on the 2 days before the test week, and is scored on the week (MAE, minutes; lower is better).

| Fold | Train days | Validation | Test week | Test rows |
|---|---|---|---|---|
| 1 | Sat 10 Oct -> Thu 19 Nov (40 days) | Fri 20 Nov, Sat 21 Nov | Sun 22 Nov -> Sun 29 Nov | 331,548 |
| 2 | Sat 10 Oct -> Thu 12 Nov (33 days) | Fri 13 Nov, Sat 14 Nov | Sun 15 Nov -> Sat 21 Nov | 332,862 |
| 3 | Sat 10 Oct -> Thu 05 Nov (26 days) | Fri 06 Nov, Sat 07 Nov | Sun 08 Nov -> Sat 14 Nov | 336,346 |
| 4 | Sat 10 Oct -> Thu 29 Oct (19 days) | Fri 30 Oct, Sat 31 Oct | Sun 01 Nov -> Sat 07 Nov | 335,891 |

| Model | fold 1 | fold 2 | fold 3 | fold 4 | mean ± std |
|---|---|---|---|---|---|
| LightGBM without air/grid/city features | 0.947 | 0.906 | 0.886 | 0.881 | 0.905 ± 0.030 |
| LightGBM | 0.952 | 0.914 | 0.891 | 0.884 | 0.910 ± 0.030 |
| Median per stop/line/hour of day | 1.020 | 0.964 | 0.959 | 0.945 | 0.972 ± 0.033 |
| Average per stop/line/hour of day | 1.037 | 0.983 | 0.970 | 0.970 | 0.990 ± 0.032 |
| Always 0 (trust the timetable) | 1.271 | 1.228 | 1.185 | 1.171 | 1.214 ± 0.045 |
| Same as one hour ago | 1.367 | 1.317 | 1.275 | 1.252 | 1.303 ± 0.050 |

LightGBM vs the best simple rule of each fold:

- fold 1: 0.952 vs 1.020 (Median per stop/line/hour of day): **6.7% better**
- fold 2: 0.914 vs 0.964 (Median per stop/line/hour of day): **5.2% better**
- fold 3: 0.891 vs 0.959 (Median per stop/line/hour of day): **7.0% better**
- fold 4: 0.884 vs 0.945 (Median per stop/line/hour of day): **6.5% better**

Mean gain 6.3% (min 5.2%, max 7.0%) over 4 folds.

**Reading it.** LightGBM beat every simple rule in all 4 folds; its edge ranges from 5.2% to 7.0%. With 4 folds, the ± is a rough spread, not a confidence interval. Later folds train on more days, so part of a difference between folds is more history, part is the week itself (holidays, disruptions). A day is flagged disrupted by comparing its median with the earlier days only, so later weeks never change it; it is still not a forecast of disruptions (it needs the whole day), and disrupted days stay in the test weeks and are scored like any other day.
