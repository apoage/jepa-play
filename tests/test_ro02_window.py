"""RO02 window logic (tools/ro02_window.py), used by the local jepa-play wrapper copy.

Brief M0: Thursday 18:30 gives about 13 hours; Friday 07:30 is inside the
window (holiday 2027-01-01) and gives until Monday 07:10; Tuesday 12:00
refuses; Saturday gives until Monday 07:10.

Expected seconds were computed independently (Thu 18:30 -> Fri 07:20 is
12 h 50 min = 46200 s, minus the 600 s margin = 45600; Fri 07:30 -> Mon 07:20
is 71 h 50 min = 258600 s, minus 600 = 258000).
"""
import datetime as dt
import importlib.util
from pathlib import Path
import subprocess
import sys
import zoneinfo

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "ro02_window.py"
TZ = dt.timezone(dt.timedelta(hours=1))  # Europe/Prague in winter, CET
MARGIN = 600


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("ro02_window", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(m)
    return m


def at(iso: str) -> dt.datetime:
    return dt.datetime.fromisoformat(iso).replace(tzinfo=TZ)


def expected(kill: str, now: str) -> int:
    return int((dt.datetime.fromisoformat(kill) - dt.datetime.fromisoformat(now)).total_seconds()) - MARGIN


def at_prague(iso: str) -> dt.datetime:
    """A datetime in the real Prague zone, where a clock change moves the offset."""
    return dt.datetime.fromisoformat(iso).replace(tzinfo=zoneinfo.ZoneInfo("Europe/Prague"))


def test_holiday_set_is_exactly_new_year_2027(mod):
    assert mod.HOLIDAYS == frozenset({dt.date(2027, 1, 1)})


def test_thursday_evening_gives_about_13_hours(mod):
    # Thu 2026-12-31 18:30 -> kill Fri 2027-01-01 07:20 (12 h 50 min), minus 600 s
    off, secs = mod.window(at("2026-12-31T18:30"))
    assert off
    assert secs == expected("2027-01-01T07:20", "2026-12-31T18:30") == 45600


def test_friday_holiday_morning_is_inside_and_runs_to_monday(mod):
    # The brief's case. Fri 07:30 is off time only because 2027-01-01 is a
    # holiday. The weekday 07:20 kill of that same Friday is already past,
    # so the next kill is Monday 2027-01-04 07:20 and the timeout is 71 h 50 m
    # minus the margin.
    off, secs = mod.window(at("2027-01-01T07:30"))
    assert off
    assert secs == expected("2027-01-04T07:20", "2027-01-01T07:30") == 258000
    ok, _ = mod.decide(at("2027-01-01T07:30"))
    assert ok


def test_holiday_only_widens_launch_not_the_timeout(mod):
    fri = at("2027-01-01T12:00")
    off_plain, secs_plain = mod.window(fri, holidays=frozenset())
    off_hol, secs_hol = mod.window(fri, holidays=mod.HOLIDAYS)
    assert not off_plain and off_hol
    assert secs_plain == secs_hol  # seconds to the kill never depend on the holiday set
    # Before the Friday 07:20 kill the holiday opens the day but the job still
    # ends ten minutes before that same Friday's kill, not Monday's.
    _, early = mod.window(at("2027-01-01T05:00"))
    assert early == expected("2027-01-01T07:20", "2027-01-01T05:00") == 7800
    # and a non-holiday Friday 05:00 is inside the window by the kit rule
    # (before 07:20) with the same timeout
    off_plain_early, secs_plain_early = mod.window(at("2027-01-08T05:00"), holidays=frozenset())
    assert off_plain_early and secs_plain_early == 7800


def test_holiday_friday_evening_goes_to_monday(mod):
    _, secs = mod.window(at("2027-01-01T18:00"))
    assert secs == expected("2027-01-04T07:20", "2027-01-01T18:00") == 220200


def test_tuesday_noon_refuses(mod):
    ok, secs = mod.decide(at("2027-01-05T12:00"))
    assert not ok
    assert secs == expected("2027-01-06T07:20", "2027-01-05T12:00")  # still reported, launch refused


def test_saturday_gives_until_monday(mod):
    off, secs = mod.window(at("2027-01-02T12:00"))
    assert off
    assert secs == expected("2027-01-04T07:20", "2027-01-02T12:00") == 155400
    ok, _ = mod.decide(at("2027-01-02T12:00"))
    assert ok


def test_next_kill_skips_weekend_days(mod):
    assert mod.next_weekday_kill(at("2027-01-02T12:00")) == at("2027-01-04T07:20")
    assert mod.next_weekday_kill(at("2027-01-03T23:59")) == at("2027-01-04T07:20")
    assert mod.next_weekday_kill(at("2026-12-31T18:30")) == at("2027-01-01T07:20")
    # exactly at the kill: that one is not in the future any more
    assert mod.next_weekday_kill(at("2027-01-04T07:20")) == at("2027-01-05T07:20")


def test_weekday_morning_before_kill_is_off_time(mod):
    off, secs = mod.window(at("2027-01-05T06:00"))
    assert off
    assert secs == expected("2027-01-05T07:20", "2027-01-05T06:00") == 4200


def test_less_than_five_minutes_left_refuses(mod):
    ok, secs = mod.decide(at("2027-01-05T07:16"))
    assert not ok
    assert secs == 240 - MARGIN
    ok2, _ = mod.decide(at("2027-01-05T07:10"))
    assert not ok2  # exactly at the margin: 0 s left


def test_naive_datetime_is_rejected_rather_than_guessed(mod):
    with pytest.raises(TypeError):
        mod.window(dt.datetime(2027, 1, 2, 12, 0))


def test_cli_at_flag_matches_function(mod):
    out = subprocess.run(
        [sys.executable, str(SCRIPT), "--at", "2027-01-01T07:30", "--quiet"],
        capture_output=True, text=True,
    )
    assert out.returncode == 0, out.stderr
    off, secs = (int(x) for x in out.stdout.split())
    assert off == 1
    assert secs == 258000


def test_cli_refuses_tuesday_noon_with_75(mod):
    out = subprocess.run(
        [sys.executable, str(SCRIPT), "--at", "2027-01-05T12:00", "--quiet"],
        capture_output=True, text=True,
    )
    assert out.returncode == 75
    assert out.stdout.split()[0] == "0"


def test_spring_forward_weekend_counts_elapsed_seconds(mod):
    # Fri 2027-03-26 18:00 -> kill Mon 2027-03-29 07:20. That Sunday has 23 hours,
    # so 60 h 20 min elapse, not 61 h 20 min. The kit wrapper's timeout used to end
    # an hour after the slice was stopped (M0F, 31 December 2026).
    off, secs = mod.window(at_prague("2027-03-26T18:00"))
    assert off
    elapsed = at_prague("2027-03-29T07:20").timestamp() - at_prague("2027-03-26T18:00").timestamp()
    assert secs == int(elapsed) - MARGIN == 216600


def test_fall_back_weekend_counts_elapsed_seconds(mod):
    # Fri 2027-10-29 18:00 -> kill Mon 2027-11-01 07:20. That Sunday has 25 hours.
    off, secs = mod.window(at_prague("2027-10-29T18:00"))
    assert off
    elapsed = at_prague("2027-11-01T07:20").timestamp() - at_prague("2027-10-29T18:00").timestamp()
    assert secs == int(elapsed) - MARGIN == 223800
