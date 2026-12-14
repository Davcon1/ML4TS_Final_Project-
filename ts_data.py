"""Data, timing rules, scored cases and model inputs.

Timing conventions (fixed before any test-period scoring; see FREEZE.json):
  * y_t is the number of rentals in the hourly interval [t, t + 1 h), local clock time.
    The row with hr = k covers k:00 to (k+1):00. A count is known as soon as its interval ends.
  * The forecast origin for day D is 00:00 on D. Horizon h = 1..24 is the interval
    [D + (h-1) h, D + h h), i.e. the row with hr = h - 1 on day D.
  * Information set at the origin: every count whose interval ended at or before the origin,
    plus the calendar of D (hour of day and the working-day flag). Weather of D is NOT in it:
    the file holds realized weather, so models that use it get privileged information.

Scoring rule: a case (origin, horizon) is scored only if its target exists, its 24-, 48- and
168-hour lags exist, and the 7-day level input is defined. Every model is scored on exactly
the same cases.

7-day level input (ridge + level): the mean of the OBSERVED hourly counts among the 168 hourly
intervals that end at or before the origin, [o - 168 h, o). Missing hours are skipped: they are
not imputed and not treated as zero, because a missing hour may be an outage or a zero-rental
hour and the file cannot tell them apart. The input is log(1 + mean). It is undefined (and the
origin is not scored) only if none of the 168 hours is observed.
"""
import csv
import math
from collections import Counter
from datetime import date, datetime, timedelta

import numpy as np

ONE_HOUR = timedelta(hours=1)
FIRST = datetime(2011, 1, 1)                  # first interval in hour.csv; ARIMA grid index 0
DATA_END = datetime(2013, 1, 1)               # end of the last interval in hour.csv
VALIDATION_START = datetime(2012, 4, 1)
TEST_START = datetime(2012, 7, 1)             # Jul-Dec 2012: reserved test period
VALIDATION_MONTHS = [(2012, 4), (2012, 5), (2012, 6)]
TEST_MONTHS = [(2012, m) for m in range(7, 13)]
LAGS = [24, 48, 168]                          # hours back from the target interval
LEVEL_HOURS = 168                             # window of the level input
TRACE_DAY = date(2012, 5, 16)                 # one validation origin written out hour by hour


def month_start(year, month):
    return datetime(year, month, 1)


def month_end(year, month):
    return datetime(year + month // 12, month % 12 + 1, 1)


def midnight(t):
    return datetime(t.year, t.month, t.day)


def grid_index(t):
    """Hour index of interval start t on the regular grid that starts at FIRST."""
    return int((t - FIRST).total_seconds() // 3600)


def _timestamp(r):
    return datetime.strptime(r["dteday"], "%Y-%m-%d") + timedelta(hours=int(r["hr"]))


# ---------------------------------------------------------------- reading
def read_timestamps(path):
    """Interval starts of every row of the file, and the calendar flags of every date.
    No counts and no weather are read, so this is safe to run on the reserved test period."""
    stamps, duplicates, flags = set(), 0, {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            t = _timestamp(r)
            duplicates += t in stamps
            stamps.add(t)
            flags.setdefault(t.date(), set()).add((int(r["workingday"]), int(r["holiday"])))
    return stamps, duplicates, flags


def read_rows(path, end):
    """Rows whose interval starts before `end`, sorted by time. Later rows are skipped while
    the file is parsed, so a validation run never holds a test-period count in memory."""
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            t = _timestamp(r)
            if t >= end:
                continue
            rows.append({
                "t": t, "hr": int(r["hr"]), "cnt": int(r["cnt"]),
                "workingday": int(r["workingday"]), "holiday": int(r["holiday"]),
                "weathersit": int(r["weathersit"]), "temp": float(r["temp"]),
                "atemp": float(r["atemp"]), "hum": float(r["hum"]),
                "windspeed": float(r["windspeed"]),
            })
    rows.sort(key=lambda r: r["t"])
    return rows


# ---------------------------------------------------------------- audit (timestamps only)
def _runs(times):
    """Group sorted hourly timestamps into runs of consecutive hours: [(start, length)]."""
    out = []
    for t in times:
        if out and t - out[-1][0] == out[-1][1] * ONE_HOUR:
            out[-1][1] += 1
        else:
            out.append([t, 1])
    return [(s, n) for s, n in out]


def audit(stamps, duplicates, flags):
    first, last = min(stamps), max(stamps)
    missing, t = [], first
    while t <= last:
        if t not in stamps:
            missing.append(t)
        t += ONE_HOUR
    gaps = _runs(missing)
    longest = max(gaps, key=lambda g: g[1])
    all_dates, d = [], first.date()
    while d <= last.date():
        all_dates.append(d)
        d += timedelta(days=1)
    rows_per_date = Counter(s.date() for s in stamps)

    def period(lo, hi):
        return sum(1 for m in missing if lo <= m < hi)

    return {
        "rows": len(stamps), "duplicate_timestamps": duplicates,
        "first_interval": str(first), "last_interval": str(last),
        "hours_in_range": grid_index(last) - grid_index(first) + 1,
        "missing_hours": len(missing),
        "missing_hours_before_validation": period(first, VALIDATION_START),
        "missing_hours_validation": period(VALIDATION_START, TEST_START),
        "missing_hours_test": period(TEST_START, DATA_END),
        "missing_hours_02_to_06": sum(1 for m in missing if 2 <= m.hour <= 5),
        "missing_by_hour_of_day": [sum(1 for m in missing if m.hour == h) for h in range(24)],
        "days_with_a_missing_hour": len(set(m.date() for m in missing)),
        "longest_gap_hours": longest[1], "longest_gap_start": str(longest[0]),
        "gaps_in_test": [{"start": str(s), "hours": n} for s, n in gaps if s >= TEST_START],
        "dates_without_rows": [str(x) for x in all_dates if rows_per_date[x] == 0],
        "dates_with_conflicting_flags": [str(x) for x, s in flags.items() if len(s) > 1],
        "rows_on_fall_clock_change_days": {"2011-11-06": rows_per_date[date(2011, 11, 6)],
                                           "2012-11-04": rows_per_date[date(2012, 11, 4)]},
        "holidays_in_test": sorted(str(x) for x, s in flags.items()
                                   if x >= TEST_START.date() and next(iter(s))[1] == 1),
    }


def coverage(stamps, months):
    """Per month: how many (origin, horizon) cases can be scored, from timestamps only.
    Also the number of observed hours in each origin's level window."""
    out = []
    for y, m in months:
        lo, hi = month_start(y, m), month_end(y, m)
        possible = target_missing = lag_missing = 0
        level_hours = []
        t = lo
        while t < hi:
            possible += 1
            if t not in stamps:
                target_missing += 1
            elif any(t - timedelta(hours=l) not in stamps for l in LAGS):
                lag_missing += 1
            if t.hour == 0:
                level_hours.append(sum((t - j * ONE_HOUR) in stamps for j in range(1, LEVEL_HOURS + 1)))
            t += ONE_HOUR
        out.append({"month": lo.strftime("%Y-%m"), "possible_cases": possible,
                    "target_missing": target_missing, "lag_missing": lag_missing,
                    "scored_cases": possible - target_missing - lag_missing,
                    "origins": len(level_hours),
                    "origins_with_incomplete_level_window": sum(1 for n in level_hours if n < LEVEL_HOURS),
                    "min_level_hours_observed": min(level_hours)})
    return out


# ---------------------------------------------------------------- inputs
def level_input(count_at, origin):
    """7-day level input for an origin (rule in the module docstring)."""
    starts = [origin - j * ONE_HOUR for j in range(1, LEVEL_HOURS + 1)]
    for s in starts:                                   # every interval has ended by the origin
        assert s + ONE_HOUR <= origin, (origin, s)
    vals = [count_at[s] for s in starts if s in count_at]
    return {"value": math.log1p(sum(vals) / len(vals)) if vals else float("nan"),
            "hours_observed": len(vals), "window_start": origin - LEVEL_HOURS * ONE_HOUR,
            "window_end": origin}


def ridge_inputs(row, count_at, level_value):
    """Ridge-family inputs for one target row, built from count_at and the calendar only.
    Returns (lag_times, lag_counts or None, x_plain, x_weather, x_level)."""
    t = row["t"]
    origin = midnight(t)
    lag_times = [t - timedelta(hours=l) for l in LAGS]
    for lt in lag_times:                               # timing rule, asserted for every case
        assert lt + ONE_HOUR <= origin, (t, lt)
    lag_counts = [count_at.get(lt) for lt in lag_times]
    if None in lag_counts:
        return lag_times, None, None, None, None
    calendar = [0.0] * 48                              # one-hot: hour of day x working day
    calendar[row["hr"] + 24 * row["workingday"]] = 1.0
    lags = [math.log(1 + c) for c in lag_counts]
    weather = [1.0 if row["weathersit"] == k else 0.0 for k in (2, 3, 4)]
    weather += [row["temp"], row["atemp"], row["hum"], row["windspeed"]]
    x_plain = calendar + lags                          # 51 columns, last 3 numeric
    x_weather = calendar + weather + lags              # 58 columns, last 7 numeric (privileged)
    x_level = x_plain + [level_value]                  # 52 columns, last 4 numeric
    return lag_times, lag_counts, x_plain, x_weather, x_level


def build_cases(rows):
    """All scorable cases in time order, with inputs. Returns (cases, count_at, dropped)."""
    count_at = {r["t"]: r["cnt"] for r in rows}
    first = rows[0]["t"]
    levels, cases, dropped = {}, [], Counter()
    for r in rows:
        origin = midnight(r["t"])
        lag_times, lag_counts, x_plain, x_weather, x_level = ridge_inputs(r, count_at, 0.0)
        if lag_counts is None:
            dropped["first_week" if r["t"] < first + LEVEL_HOURS * ONE_HOUR else "lag_on_missing_hour"] += 1
            continue
        if origin not in levels:
            levels[origin] = level_input(count_at, origin)
        lev = levels[origin]
        if lev["hours_observed"] == 0:
            dropped["level_undefined"] += 1
            continue
        x_level[-1] = lev["value"]
        cases.append({"t": r["t"], "origin": origin, "h": r["t"].hour + 1, "cnt": r["cnt"],
                      "workingday": r["workingday"], "holiday": r["holiday"],
                      "lag_times": lag_times, "lag_counts": lag_counts,
                      "level_hours": lev["hours_observed"], "level_value": lev["value"],
                      "x_plain": x_plain, "x_weather": x_weather, "x_level": x_level})
    return cases, count_at, dict(dropped)


def future_blind_check(rows, count_at, cases, origin):
    """Replace every count at or after the origin with a different number and rebuild the
    inputs of that origin's cases: they must not change. Returns the number of cases checked."""
    poisoned = {t: (c * 7 + 13 if t >= origin else c) for t, c in count_at.items()}
    by_t = {r["t"]: r for r in rows}
    lev = level_input(poisoned, origin)
    checked = 0
    for c in cases:
        if c["origin"] != origin:
            continue
        _, lag_counts, x_plain, x_weather, x_level = ridge_inputs(by_t[c["t"]], poisoned, lev["value"])
        assert lag_counts == c["lag_counts"] and x_plain == c["x_plain"], c["t"]
        assert x_weather == c["x_weather"] and x_level == c["x_level"], c["t"]
        checked += 1
    return checked


# ---------------------------------------------------------------- ARIMA grid
def hourly_grid(rows, end):
    """Regular hourly grid from FIRST to `end` for the ARIMA family.
    z = log(1 + cnt), NaN where the hour is missing; cal = 48 hour x working-day indicators;
    weather = 7 realized-weather columns (privileged models only)."""
    n = grid_index(end)
    z = np.full(n, np.nan)
    weather = np.zeros((n, 7))
    flag = {}
    for r in rows:
        i = grid_index(r["t"])
        z[i] = math.log1p(r["cnt"])
        w = r["weathersit"]
        weather[i] = [w == 2, w == 3, w == 4, r["temp"], r["atemp"], r["hum"], r["windspeed"]]
        flag[r["t"].date()] = r["workingday"]
    # The working-day flag is a property of the date (calendar, known in advance).
    workingday = np.zeros(n, dtype=int)
    for d in range(n // 24):
        day = (FIRST + timedelta(days=d)).date()
        assert day in flag, "no row for %s: its working-day flag is unknown" % day
        workingday[d * 24:(d + 1) * 24] = flag[day]
    cal = np.zeros((n, 48))
    cal[np.arange(n), (np.arange(n) % 24) + 24 * workingday] = 1.0
    return z, cal, weather, workingday
