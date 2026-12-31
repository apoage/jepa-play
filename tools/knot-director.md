# Local Knot director

On 29 December 2026 in Prague, J790 exited successfully at 10:06:11,
the interactive director completed its turn at 10:06:20 and J791 exited
successfully at 10:06:32. The next turn started at 18:46:15. Append-only
launch rows still said RUNNING. No independent research timer was active
when inspected. There is no evidence identifying a lost notification or
a crash as the cause. The process relied on another turn arriving.

## Inspect or pause

From the checkout on the director workstation, use the user service manager.

```bash
systemctl --user list-timers knot-watch.timer
cat .data/director/heartbeat.json
/usr/bin/python3 tools/knot_director.py status
journalctl --user -u knot-watch.service -n 8
touch .data/director/STOP
```

The STOP file prevents new work through the wrapper. Check the director
unit before manually taking over. To interrupt an active continuation use
`systemctl --user stop knot-director.service`. This does not cancel separate
leased jobs. An aborted or newer interactive turn invalidates the previous
handoff. Never rearm against an owner stop. An active interactive turn
without session writes for 20 minutes is marked stale-busy and requires
inspection. An unfinished turn could be waiting for approval.

## Handoff

Use only on an authorized local checkout. The timer inspects lifecycle
metadata for the specific armed thread. It writes one heartbeat per minute,
checks for completion records and respects a two-minute quiet period. The
director service runs a single Codex CLI job with workspace-write
sandbox and automatic approval review. No terminal injection or cloud access
to the checkout is required. The supervisor never grants permissions. A
user service requires the user manager to be running.

Each authorized cycle takes one assignment from [the research tree](../research-tree.md).
Follow [AGENTS.md](../AGENTS.md) for owner permissions, review, publication
and data handling. Record each approved assignment in `orch/tree-queue.tsv`
on one tab-separated line, without a header. Fields are a fresh J number,
node ID, kind (research, build, test or review) and a single-line task brief.
Name a reviewer independent of the builder. The first unfinished row must
refer to an open or unclear node whose prerequisites work. Completed and
blocked jobs are skipped, so the next unfinished row runs.

A future, explicitly authorized handoff needs a live owner turn and
`.data/director/handoff.md`. The `arm` command binds it to the current session.
The unit template in `tools/systemd` allows the one task to finish. Changing
the template does not update a running user manager. Keep one director lock
through completion. Check status and the service before any takeover.

The last line of the worker reply must begin with `DONE ` and identify
evidence. A `BLOCKED` reply or a failed exit sets that job aside: the
supervisor lists it under `blocked_jobs` in `progress.json`, writes
`.data/director/owner-alert.json`, prints a notice and requests a local
desktop notification, then takes the next assignment. Consult the per-job
reply and last.log. The owner re-queues a set-aside job by removing it from
`blocked_jobs`. An interrupted or ambiguous run, an invalid queue or a missing
receipt still stops continuation. Reconcile any interrupted job with the owner
before clearing its running marker. When nothing has landed on main for twelve
hours or ten jobs, the owner is told once per window and work continues
(owner, 31 December 2026: notify and keep going). The heartbeat reports the
pending notice as `stalled`. A task that reaches the twelve-hour limit is
interrupted for reconciliation and keeps the lock until then. On timeout
inspect leased work separately.

For new workers use `/usr/bin/python3 tools/knot_director.py dispatch agy orch/tasks/J123-example.md`
with the actual new brief. A task-specific lock covers quota and capacity checks.
An atomic claim survives interruption. Successful exits, logs, handbacks and
prior launch rows prevent repeats. A capacity refusal before launch releases
the claim. An ambiguous launch requires manual reconciliation against systemd,
worktrees and artifacts. Legacy direct dispatchers do not take this lock.

The dispatch command assigns agents. Experiments use the project resource
managers directly. Check for an existing run, read the current remote rules
and check occupancy before using the RO02 wrapper. It removes its temporary
run directory on exit. Verify the returned contents and digests before
removing only the matching run's dedicated recovery files. An uncertain
return requires reconciliation before cleanup or a retry.

For long verification and remote jobs, list their exact logs when arming.
For example, use `arm 0 /tmp/j922-full.log /tmp/j926.log`. A completed
pytest summary or the RO02 wrapper's final cleanup line adds a completion
event during normal backoff. An unsuccessful exit also merits
triage. Check exit status, files and digests before accepting a result.
Ordinary progress lines cannot reset the landing counter. Watch only fresh
job-specific files owned by the current user. The monitor ignores symlinks.
