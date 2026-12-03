# v4.0 challenger: executable design proposal

Status: design requirements documented in legacy v4.0-test learning rows; implementation not yet built or validated. Name the first executable version `v4.0-test.1` (proposed). Use an explicit configuration manifest; obtain owner sign-off on assumptions before freezing the prospective cohort. Do not optimize on November test outcomes.

## Shared feature snapshot (as-of only)

Official game/player/team IDs; scheduled and known actual tipoff; roster and injury report snapshot; lineup/availability evidence and check time; projected role, minutes and restrictions; season and last 5/10/20 logs strictly before cutoff; role-conditioned minutes and per-minute opportunities; attempts and conversions; pace, opponent, rest/back-to-back, travel, spread/total if verifiably available; threshold/source provenance; external forecasts as diagnostics (same player/game/stat/line, timestamped, no invented consensus). Record null for unavailable data, not guessed values. Exclude missing critical eligibility and feature inputs. External forecasts optional and never substitute for model output.

## Proposed generative model

Implement modules independently, with data-driven estimators fitted only on eligible pre-cutoff training data. Where data lacks sufficient support, use a separately labeled simpler baseline or reject that market. All distribution choices below are proposals, not claims of a previously implemented engine.

| Module | Proposed implementation |
|---|---|
| Game scenario | Categorical latent competitive/normal/blowout; overtime conditional on close game. Estimate probabilities from historical pregame features, not final spread. Estimate team possessions conditional on pace/scenario. |
| Minutes | Role-conditioned empirical or truncated distribution by scenario, including foul trouble, rotation uncertainty, blowout, close fourth quarter and overtime. Bound regulation player minutes 0..48; OT adds at most 5 per period. Team minutes consistency if modelling joint players. Separate DNP/availability from conditional-on-playing forecast. |
| Role & injury redistribution | Estimate teammate-off versus on rotation/usage changes from earlier games with shrinkage, avoid double-counting pace/minutes. Reject uncertain restrictions. |
| Opportunities | Count draws conditional on minutes, role, pace and latent usage. Use Poisson or negative binomial when overdispersion supported; model uncertainty in rates. If no actual opportunity data, label per-minute realized-event proxy, not potential assists or rebound chances. |
| Conversion | Conditional binomial or beta-binomial from attempts/chances. For scoring, draw 2PA/3PA/FTA and conversions separately, ensure 3PA <= FGA. PTS = 2*2PM + 3*3PM + FTM. For AST use potential assists and teammate conversion if sourced; otherwise event-count proxy. |
| Rebounds & rare events | Conditional rebound chances and conversion if available, otherwise count model. Steals/blocks use count distributions with dispersion estimated pre-cutoff; do not assume normality. |
| Composites / period markets | Compute P+A, P+R, PRA, STL+BLK from joint draw components. Preserve shared game/role latent variables; use official period-specific features for Q1, not full-game scaling. Exclude unsupported markets. |

Train with date-aware splits and regularization: e.g. shrink recent role-conditioned opportunity/efficiency rates toward longer-run role data with strength selected on earlier training history only. Avoid leakage from finalized season aggregates calculated after the forecast date. No fixed percentages or fitted coefficients are known from the legacy model. Document exact weights, dispersion, clipping, priors, scenario fitting, fallback rules and data cutoffs before first run. Use `Decision record` for each choice.

## Simulation contract

Vectorized NumPy draws, nominal 10,000 per eligible candidate (actually executed, not requested only); deterministic seed from stable hash of model version + candidate ID + frozen input hash, explicit RNG algorithm and library versions. Shared game scenario draws for same-game candidates and multi correlation, no reseeding components in a way that creates spurious independence. Store mean, p10/p50/p90 (and p95 for upper-tail analysis), minutes quantiles, opportunities, conversions, P(over), P(under), P(push), probability SE, actual draw count, seed, config and code hash. Monte Carlo error sqrt(p*(1-p)/n) is sampling error only, not model or data uncertainty. For integer lines use conditional W/(W+L) for Brier and separately report push probability. Retain raw and any separately trained calibrated probability. No calibrated label until temporal validation.

Run base, single-factor and combined adverse +/-15% minutes and usage/rate stresses, bounded by opportunity constraints; also cold/hot conversion, close-game and OT tails. Stress weights are not inferred from N24 outcomes. Report scenario probabilities and sensitivity. If inputs or computation fail, do not manufacture simulations: label `HEURISTIC` with supported probability or no probability, zero stake, excluded from simulated paired cohort unless both legitimate models ran.

## Publication policy

For scheduled singles, inspect each game independently 0-90 minutes before scheduled tip; prioritize <=60 minutes. Verify actual unstarted status immediately before durable write. Manual run may cover any unstarted game. Up to five selected singles per Sydney date; fewer if evidence insufficient. No forced count; record all screened directional candidates and rejections. A game with missing data cannot block others. Healthy player absent from a complete current submitted team injury report may be `EXPECTED_AVAILABLE` with credible rotation and no conflicting status; distinguish from `CONFIRMED_AVAILABLE`. Reject OUT, DOUBTFUL, QUESTIONABLE, uncleared PROBABLE, unknown/conflicting status, missing team report or uncertain minutes cap. Confirm roster/opponent. Attempt late check 15-30 minutes before each game, disclose actual timestamps/cadence. Append scratch warning without altering frozen picks.

One daily multi concept at most, whole-slate search before earliest included leg tips, preferably 4-6 legs only if justified; fewer or none is valid. No started legs. Do not multiply marginals and call it calibrated joint probability. Do not delay singles. For initial deployment all selections and concepts are zero-stake. Later price-verified paper evaluation requires owner-approved thresholds, exact independently verified combined builder price for a multi and validated joint method. No actual betting.

## Testable hypotheses

1. Minutes distribution and scenario tails reduce minute MAE and Brier versus control.
2. Opportunity/conversion separation reduces stat MAE and improves Brier, especially scoring markets.
3. Shrinkage and injury redistribution improve paired forecasts without increasing roster/data errors.

Freeze hypotheses and cohort definition pre-run. No market weighting based on tiny November samples. Assess after 100 paired non-void decisions with game/day cluster uncertainty; sufficient sample is necessary, not sufficient, for promotion.
