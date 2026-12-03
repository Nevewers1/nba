# v3.9 control: reconstruction specification

## Evidence available

N24-01 to N24-05 and N24 screen candidates in the snapshot are the most recent recorded v3.9-test forecasts. Notes contain projected minutes, projected stat, per-minute proxy, raw probability, adverse joint minutes/rate probability, and 35% shrink toward 0.5. No implementation, full feature data, exact ranking function, or complete distributions survive. The five selected probabilities were 0.77, 0.61, 0.61, 0.58, 0.54. Preserve them verbatim, including rounding anomalies. They are historical uncalibrated estimates, not reproducible ground truth.

## Proposed frozen reconstruction (new ID: v3.9-reconstructed-1)

1. For a candidate with expected minutes M and expected stat rate r per minute, define lambda = M*r. Estimate inputs using pregame-only, role-adjusted game logs and shared feature builder; document source and estimator, weights, missing-data policy, sample size. Record legacy manually supplied projections separately; do not recreate historical snapshots with hindsight.
2. For nonnegative integer count markets use Poisson(lambda) as baseline, with probabilities from exact CDF. Points baseline may use normal distribution with legacy illustrative SD=7; use continuity correction for integer outcomes. That SD was observed for an N24 points candidate, not established as a universal fit. For unsupported composite or period markets specify/test a baseline before publishing. Never assume component independence for a composite without labeling it.
3. For integer threshold t, P(over)=P(X>t), P(under)=P(X<t), P(push)=P(X=t). For half lines no push. Store all three. For conditional-on-decision calibration, divide directional probability by 1-P(push); shrink that probability toward 0.5 by 35% (p' = 0.65*p + 0.175). Preserve push mass when converting back to unconditional probabilities. Legacy notes usually use half-lines, so this integer rule is a proposed extension.
4. Adverse stress: for an Over reduce minutes and rate each by 15%; for Under increase each by 15%. Apply physically valid bounds. This is multiplicative joint stress, not a 15% total change. Recompute distribution; retain base, adverse, favorable, and single-factor sensitivities. Legacy adverse values sometimes differ from a literal reconstruction: document discrepancies, do not tune to match.
5. Output expected stat, minutes, directional probabilities, push mass, stress results, input/source timestamp, model and config hashes. No price or stake unless independently verified and enabled by paper policy.

## Paired evaluation contract

Use the same as-of feature snapshot and the same immutable candidate key as v4.0. Freeze control and challenger probabilities for the same side, not two differently chosen markets. Use challenger-primary selection for the paired selected subset; also compare all eligible paired screening candidates. Report directional probabilities separately from ranking performance. Do not label v3.9-reconstructed-1 as historical v3.9-test or claim historical reproduction. Finalize and lock an estimator manifest before first prospective pair; any material changes create a new cohort. No refit before 100 non-void pairs.
