# Historical learnings and controlled experiments

Full original 33 learning rows are in `data/model_learnings.csv` and the workbook. Preserve them, including caveats. The below is a synthesis, not a claim every old result has been independently reverified.

| Observed weakness / example from notes | Controlled experiment |
|---|---|
| Overweight recent hit rates | Compare pre-cutoff role-shrunk longer-run rates to recent-only baseline; no weight changes before prospective validation. |
| Wrong team/player assignments; Allen DNP | Hard official roster/game/availability gate; measure invalid identity and late scratch rates, record actual recheck timestamps. DNP never a winning Under. |
| SGA 40 points on 26 FGA vs Under 31.5; external Cunningham 2OT miss | Evaluate high-usage FGA/FTA upper tails, close-game/OT scenario; compare Brier and coverage. External slips are not model results. |
| Siakam scoring miss at expected minutes; Bane 3/8 from three | Separate volume and conversion; measure stat forecast MAE and distribution coverage. |
| Williamson/Coward minutes shortfall in blowout/rotation | Compare projected minutes quantiles and actual minutes; test low-minute scenario. |
| Sharpe assists despite fewer minutes; Murray assist Under miss | Model per-minute opportunity plus conversion and extended minutes, measure assist errors rather than just hit rate. |
| Turner blocks Under miss despite ordinary minutes | Evaluate count dispersion and calibration, avoid treating rare events as deterministic averages. |
| Prior unpriced multi wins | Separate leg outcomes from financial results; no joint probability claim without correlation evidence. |
| N24 adverse stress can be weak despite high raw probability | Freeze base and adverse probabilities separately; never treat stress test as passed simply because base probability is high. |

### Active v4.0-test requirements from 30 November

Minutes scenario distribution; role-adjusted shrinkage; separate conversion, 10k actual draws where feasible; injury redistribution and superstar upside; matched v3.9 control/v4.0 challenger; settlement within 24h where possible; always preserve defensible unpriced predictions; no made-up data. No promotion before 100 paired non-void outcomes. Accuracy >=65% and Brier <0.22 are aspirational, not proof or guaranteed thresholds. No automatic weights for assists/rebounds despite good small-sample history.

### Diagnostics

For every eligible forecast record expected and actual minutes, usage, FGA/FTA/3PA, potential assists, rebound chances, conversion, pace/rest if available, stat and signed margin. Actual metrics must have sources; do not infer potential assists from assists. Use multiple nonexclusive cause codes: `MINUTES_SHORT`, `MINUTES_HIGH`, `ROTATION`, `INJURY_LATE`, `ROLE_SHIFT`, `OPPORTUNITY_LOW/HIGH`, `CONVERSION_LOW/HIGH`, `PACE`, `FOUL`, `BLOWOUT`, `OT_TAIL`, `USAGE_FTA_SPIKE`, `IDENTITY_MISMATCH`, `MISSING_DATA`, `UNEXPLAINED`. Distinguish evidence from inference; do not attribute causal effects from one game. Compare wins as well as misses.

Daily learning entry: date, model version, factual evidence and source, hypothesis, exact prospective comparison group, metric and stopping criterion, uncertainty and status. During v4.0 cohort, changes become proposed experiments, not automatic refits. Report only 1-3 actionable lessons with new settled evidence; no speculative entries for zero-change days.
