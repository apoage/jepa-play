#!/usr/bin/env python3
"""RO02 launch window and seconds-until-kill.

Used by the jepa-play copy of the kit wrapper (kept local, next to the dispatch files) and by
tests/test_ro02_window.py. Tracked here because it holds no host, user or path of the server.

The kit wrapper (orch-kit/ro02.sh) has one inline check: off time is
Mon-Fri 18:00 to 07:20 and the whole weekend; the timeout ends ten minutes
before the next weekday 07:20, because that is when RO02 stops everything in
experiments.slice.

This module keeps that logic as a function and adds one thing the kit lacks:
a holiday set. A holiday date *only widens the launch check*: on 2027-01-01
(Friday) the wrapper may start jobs during the day. The timeout is not
widened. The remote kill is exp-evict.timer with OnCalendar=Mon..Fri 07:20
and no holiday calendar, so it fires on Friday 2027-01-01 07:20 whether or
not that is a holiday.

Usage:
    tools/ro02_window.py [--at YYYY-MM-DDTHH:MM[:SS]] [--tz Europe/Prague]

Prints two integers on one line: ``<off 0|1> <seconds until kill minus 600>``.
Exit 0 when inside the window with more than 300 s left, 75 otherwise
(the same exit code the kit wrapper uses for "not in off time").
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
import zoneinfo

TZ = "Europe/Prague"
KILL = (7, 20)           # weekday 07:20 Europe/Prague
EVENING = 18             # off time starts at 18:00
MARGIN = 600             # stop ten minutes before the kill
MIN_LEFT = 300           # refuse to launch with under five minutes left

# Owner, 31 December 2026: New Year's Eve and New Year's Day are days off.
# Only the launch check is widened; see module docstring.
HOLIDAYS = frozenset({dt.date(2027, 1, 1)})


def next_weekday_kill(now: dt.datetime) -> dt.datetime:
    """The first weekday 07:20 strictly after ``now`` (weekend days skipped).

    The result carries ``now``'s tzinfo, so ``now`` must be an aware datetime
    in the Prague zone for the 07:20 to mean what the remote timer means.
    """
    t = dt.datetime.combine(now.date(), dt.time(KILL[0], KILL[1]), tzinfo=now.tzinfo)
    while t <= now or t.weekday() >= 5:
        t += dt.timedelta(days=1)
    return t


def window(now: dt.datetime, holidays: frozenset[dt.date] = HOLIDAYS) -> tuple[bool, int]:
    """Return (inside_window, seconds_left).

    inside_window is the kit rule, widened by ``holidays``: on a holiday the
    whole day is off time. seconds_left is measured to the next *weekday*
    07:20 kill minus the margin and is never widened, so a holiday that falls
    on a weekday still ends the job before that morning's kill.
    """
    if now.tzinfo is None:
        raise TypeError("now must be timezone-aware (Europe/Prague on RO02)")
    wd = now.weekday()  # Mon=0
    today = now.date()
    off = (
        wd >= 5
        or today in holidays
        or now.hour >= EVENING
        or (now.hour, now.minute) < KILL
    )
    kill = next_weekday_kill(now)
    # Elapsed seconds, not wall-clock: a weekend with a clock change has 23 or 25 hours
    # (M0F found the one-hour overrun on the spring-forward weekend of 2027).
    secs = int(kill.timestamp() - now.timestamp()) - MARGIN
    return off, secs


def decide(now: dt.datetime, holidays: frozenset[dt.date] = HOLIDAYS) -> tuple[bool, int]:
    off, secs = window(now, holidays)
    return (off and secs > MIN_LEFT), secs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--at", help="fixed time YYYY-MM-DDTHH:MM[:SS] (Prague, or --tz)")
    ap.add_argument("--tz", default=TZ)
    ap.add_argument("--quiet", action="store_true", help="print only the two integers")
    a = ap.parse_args(argv)
    tz = zoneinfo.ZoneInfo(a.tz)
    now = dt.datetime.fromisoformat(a.at).replace(tzinfo=tz) if a.at else dt.datetime.now(tz)
    ok, secs = decide(now)
    if not a.quiet:
        kill = next_weekday_kill(now)
        print(
            f"ro02-window: now={now:%a %Y-%m-%d %H:%M} kill={kill:%a %Y-%m-%d %H:%M} "
            f"left={secs}s ok={int(ok)}",
            file=sys.stderr,
        )
    print(int(ok), secs)
    return 0 if ok else 75


if __name__ == "__main__":
    sys.exit(main())
