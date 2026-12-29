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
director service runs a separate bounded Codex CLI job with workspace-write
sandbox and automatic approval review. No terminal injection or cloud access
to the checkout is required. The supervisor never grants permissions. A
user service requires the user manager to be running.

1. Prepare private next actions in `.data/director/handoff.md`. Include active
   lease IDs, outputs, review dependencies and blocked lanes.
2. With the interactive lead active, run `/usr/bin/python3 tools/knot_director.py arm`.
   An optional integer delays recovery by that many seconds for a legitimate wait.
3. Verify status is busy. The user units in `tools/systemd` assume the checkout
   is at `%h/jepa-play`. Inspect them first. Link private copies of both service
   units with `systemctl --user link` and enable the timer using
   `systemctl --user enable --now` with its absolute path.
4. Check that the heartbeat timestamp advances. Do not start a second director
   manually. The service has a 15-minute timeout and a process lock. Three
   no-progress attempts block further retries until a ledger change or new
   completion record. Check private last.log and approval or resource limits.
   Record progress only when real work occurs. A blocked publication is
   independent of research scheduling.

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
event even after earlier retries ran out. An unsuccessful exit also merits
triage. Check exit status, files and digests before accepting a result.
Ordinary progress lines cannot reset the retry count. Watch only fresh
job-specific files owned by the current user. The monitor ignores symlinks.
