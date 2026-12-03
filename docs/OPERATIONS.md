# Operations and failure recovery

## Jobs (proposed, not enabled)

Data collector fetches official schedule/injury/roster/log snapshots with source timestamps and freshness rules. Scheduled pregame worker checks each upcoming game independently within 90 minutes, prioritizes <=60 min; manual can check all unstarted games. Use actual tipoff guard immediately before transaction; if uncertain, skip. Late availability checks 15-30 minutes before tip where scheduler permits, record time and scratch warnings. Target 5 singles daily and one justified multi, fewer/no picks acceptable. Multi scans whole slate before earliest leg, no started legs. Day boundary Australia/Sydney via zoneinfo; persist UTC. Keep legacy 12 Nov marker unchanged.

Independent settlement worker enumerates all pending IDs (oldest first), commits final verified rows individually and reconciles. Daily summary at 20:00 Sydney after processing available finals; if unfinished keep pending and retry. Suggested more frequent final polling independent of summary; choose cadence after provider/rate-limit testing. No 20:00-only assumption that all games final. Use lease/single-writer guard and idempotent job keys; bounded batches, timeouts, retry per game. Scheduler must not promise exact 15-30 min recheck if cadence insufficient.

Outbox mirrors validated changes to Google Sheet after owner authorization, using exact row ID and readback. No silent write failures. If DB success + Sheet failure, report DB result and pending sync separately. If failure before freeze, do not describe picks as frozen. Notification only on new approved frozen picks, material scratches, completed settlement/learning, or required failure gate. Daily report concise with date, counts, daily and cumulative accuracy/P-L by cohort, pair count, blockers and 1-3 lessons. For no changes/no blockers, quiet. Record run ID, timestamps, version, source freshness, attempted/processed IDs, errors, readback checks and next retry. Do not treat completed scheduler run status as successful model execution.

## Runbook

1. Check `status` (DB, provider, pending, outbox, last successful model run and next jobs). Inspect raw evidence before retrying.
2. Retry one failing game/record, not entire slate; verify identity and final source.
3. Read back settlement transaction and reconcile derived totals. Sync only authorized destinations; report if outbox blocked.
4. For source outage, keep existing immutable forecasts; reject new picks missing critical data; retry and log coverage gap.
5. For model failure, output transparent research-only zero-stake heuristic only if defensible and pretip; no fabricated paired results or simulation counts. Otherwise data failure.
6. Backup and restore-test durable DB, raw source archive, config manifests and logs. Rotate credentials outside repo. No paid service activation without approval.
