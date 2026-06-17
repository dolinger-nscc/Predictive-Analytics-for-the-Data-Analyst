# Predictive Analytics for the Data Analyst: A Practical Guide from Python to Machine Learning

&copy; Patrick Scott Dolinger, 2025
Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

You are free to share and adapt this material for any purpose, even commercially, as long as you give appropriate credit, provide a link to the license, and indicate if changes were made.

---

# Section 4: Data Wrangling Deep Dive

## Chapter 22: Advanced Datetime Operations

### Learning Objectives

By the end of this chapter, you will be able to:

1. Explain the datetime hierarchy in Python and Pandas and convert between each representation
2. Localize timezone-naive datetimes and convert between timezones using the UTC-first pattern
3. Handle daylight saving time edge cases for the ambiguous and non-existent hours
4. Compute business-day-adjusted intervals and flag SLA compliance
5. Resample a time-indexed DataFrame to different frequencies and fill gaps
6. Apply rolling, expanding, and shift window functions to create temporal features
7. Engineer cyclical datetime features using sine/cosine encoding for machine learning
8. Build a complete datetime feature set for a customer churn prediction model

---

### Introduction

Chapter 17 introduced `pd.to_datetime()` and the `.dt` accessor — the tools for parsing dates and extracting simple components like year, month, and day. That is enough for basic time-related operations. It is not enough for the kinds of datetime problems that appear in professional analytical work.

Real-world datetime data is hard in specific, predictable ways. A global e-commerce platform stores transaction timestamps in UTC but needs to analyze them in the local time of each customer's region — and getting timezone conversion wrong shifts every transaction by hours, silently misattributing them to the wrong day or hour. A customer service system measures response time in business days, not calendar days — a ticket opened at 4:59 PM on Friday and resolved at 9:01 AM on Monday took 2 minutes of business time, not 64 hours. A subscription platform needs to know a customer's "30-day rolling revenue" and "revenue 30 days ago" — both require window operations that simple `.groupby()` cannot express.

This chapter handles all three categories: timezone arithmetic, business-day arithmetic, and temporal aggregation. It closes with a section on datetime feature engineering — the transformation of raw timestamps into features that machine learning models can actually learn from.

---

### 22.1 The Datetime Hierarchy in Python and Pandas

Three distinct datetime types coexist in the Python data science ecosystem. They appear in different contexts and have subtly different behaviors:

| Type | Origin | Timezone-aware? | Used for |
|---|---|---|---|
| `datetime.datetime` | Python stdlib | Optional (with `tzinfo`) | Python-level operations, `zoneinfo` |
| `pd.Timestamp` | Pandas | Optional | Pandas scalar datetime |
| `np.datetime64` | NumPy | No | NumPy array element |
| `pd.Series` of `datetime64[ns]` | Pandas | No (or with `tz=`) | DataFrame columns |

```python
import pandas as pd
import numpy as np
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo      # Python 3.9+

# Python datetime
py_dt = datetime(2024, 3, 15, 14, 30, 0)
print(f"Python datetime: {py_dt}  type: {type(py_dt).__name__}")

# Pandas Timestamp — a subclass of Python datetime
pd_ts = pd.Timestamp("2024-03-15 14:30:00")
print(f"Pandas Timestamp: {pd_ts}  type: {type(pd_ts).__name__}")

# NumPy datetime64
np_dt = np.datetime64("2024-03-15T14:30:00")
print(f"NumPy datetime64: {np_dt}  type: {type(np_dt).__name__}")

# They are compatible but not identical
print(f"\npy_dt == pd_ts: {py_dt == pd_ts}")    # True — Timestamp is a datetime subclass
```

#### Timezone-Naive vs. Timezone-Aware

The most consequential distinction in datetime handling is between **naive** datetimes (no timezone information) and **aware** datetimes (include timezone information):

```python
# Naive — no timezone information
naive = pd.Timestamp("2024-03-15 14:30:00")
print(f"Naive:  {naive}  tzinfo: {naive.tzinfo}")    # None

# Aware — includes timezone
aware_utc = pd.Timestamp("2024-03-15 14:30:00", tz="UTC")
aware_est = pd.Timestamp("2024-03-15 14:30:00", tz="America/New_York")
print(f"UTC:    {aware_utc}")
print(f"EST:    {aware_est}")

# Comparing aware and naive raises TypeError
try:
    comparison = naive < aware_utc
except TypeError as e:
    print(f"\nExpected error: {e}")
    print("Cannot compare naive and aware datetimes")
```

This is the most common source of datetime bugs in analytical pipelines: naive timestamps from a CSV file compared against an aware timestamp from an API, silently producing wrong results or crashing.

**The UTC-first rule:** Always work in UTC internally. Convert to local time only at the display layer. This eliminates timezone conversion bugs completely — every operation happens on a single consistent reference frame.

#### Converting Between Types

```python
# Timestamp → Python datetime
pd_ts   = pd.Timestamp("2024-03-15 14:30:00")
py_dt   = pd_ts.to_pydatetime()
print(f"to_pydatetime(): {py_dt}  type: {type(py_dt).__name__}")

# Python datetime → Timestamp
ts_from_py = pd.Timestamp(py_dt)
print(f"From pydatetime: {ts_from_py}")

# numpy datetime64 → Timestamp
np_dt    = np.datetime64("2024-03-15T14:30:00")
ts_from_np = pd.Timestamp(np_dt)
print(f"From numpy: {ts_from_np}")

# Series → datetime64[ns]
dates_str = pd.Series(["2024-01-15", "2024-02-28", "2024-03-10"])
dates_dt  = pd.to_datetime(dates_str)
print(f"\nSeries dtype: {dates_dt.dtype}")    # datetime64[ns]
```

---

### 22.2 Timezone-Aware Operations

#### Localizing Naive Datetimes

A naive datetime has no timezone — it represents a "wall clock" reading with no context. Localizing assigns a timezone to a naive datetime, treating the recorded time as having been observed in that zone:

```python
import pandas as pd
import numpy as np

rng = np.random.default_rng(42)

# Simulate a global transaction dataset with timestamps recorded in local time
n = 300
local_times = pd.date_range("2024-01-01", periods=n, freq="h")

transactions = pd.DataFrame({
    "transaction_id": [f"TXN-{i:05d}" for i in range(n)],
    "timestamp_local": local_times,
    "region":         rng.choice(["East_US", "West_US", "London", "Sydney"], n),
    "revenue":        rng.lognormal(7.5, 0.5, n),
})

# The timestamps are naive — no timezone recorded
print(f"timestamp_local dtype: {transactions['timestamp_local'].dtype}")
print(f"tzinfo: {transactions['timestamp_local'].dt.tz}")    # None

# Map regions to timezone strings
REGION_TIMEZONES = {
    "East_US": "America/New_York",
    "West_US": "America/Los_Angeles",
    "London":  "Europe/London",
    "Sydney":  "Australia/Sydney",
}

# Localize and convert to UTC for each region
def localize_to_utc(group_df, tz_string):
    """Localize a naive timestamp column to the given timezone and convert to UTC."""
    return (
        group_df["timestamp_local"]
        .dt.tz_localize(tz_string, ambiguous="NaT", nonexistent="NaT")
        .dt.tz_convert("UTC")
    )

utc_timestamps = []
for region, tz_str in REGION_TIMEZONES.items():
    mask = transactions["region"] == region
    utc_ts = localize_to_utc(transactions[mask], tz_str)
    utc_timestamps.append(utc_ts)

transactions["timestamp_utc"] = pd.concat(utc_timestamps).sort_index()

print("\nBefore and after UTC conversion (sample):")
sample = transactions[["transaction_id","region","timestamp_local","timestamp_utc"]].head(8)
print(sample.to_string(index=False))
```

#### Converting Between Timezones

Once stored in UTC, converting for display is straightforward:

```python
# Convert UTC to specific local timezones for display
transactions["timestamp_london"] = (
    transactions["timestamp_utc"]
    .dt.tz_convert("Europe/London")
)

transactions["timestamp_sydney"] = (
    transactions["timestamp_utc"]
    .dt.tz_convert("Australia/Sydney")
)

print("\nTimezone comparison for one transaction:")
row = transactions.iloc[100]
print(f"  UTC:    {row['timestamp_utc']}")
print(f"  London: {row['timestamp_london']}")
print(f"  Sydney: {row['timestamp_sydney']}")
```

#### Daylight Saving Time Edge Cases

Daylight saving time (DST) creates two problematic clock moments every year:

**The "spring forward" gap:** Clocks jump forward at 2:00 AM, so times between 2:00 and 3:00 AM do not exist. Any timestamp recorded in this window is **nonexistent**.

**The "fall back" ambiguity:** Clocks fall back at 2:00 AM, so times between 1:00 and 2:00 AM occur twice. Any timestamp recorded in this window is **ambiguous** — it could be the first or second occurrence.

```python
# Demonstrate the spring-forward gap (March 10, 2024 in US Eastern time)
# Clocks spring from 2:00 AM to 3:00 AM — the 2:30 AM hour does not exist

nonexistent_time = pd.Series([pd.Timestamp("2024-03-10 02:30:00")])

# nonexistent="raise" — raises pytz.exceptions.NonExistentTimeError
# nonexistent="NaT"   — converts to NaT (recommended for pipelines)
# nonexistent="shift_forward" — shifts to 3:00 AM (the next valid time)

result_nat   = nonexistent_time.dt.tz_localize("America/New_York",
                                                 nonexistent="NaT")
result_shift = nonexistent_time.dt.tz_localize("America/New_York",
                                                 nonexistent="shift_forward")

print("Spring forward (2024-03-10 02:30 Eastern):")
print(f"  nonexistent='NaT':          {result_nat.iloc[0]}")
print(f"  nonexistent='shift_forward':{result_shift.iloc[0]}")

# Demonstrate the fall-back ambiguity (November 3, 2024 in US Eastern time)
# 1:30 AM occurs twice — once as EDT (UTC-4) and once as EST (UTC-5)

ambiguous_time = pd.Series([pd.Timestamp("2024-11-03 01:30:00")])

result_first  = ambiguous_time.dt.tz_localize("America/New_York",
                                                ambiguous=True)   # First occurrence (EDT)
result_second = ambiguous_time.dt.tz_localize("America/New_York",
                                                ambiguous=False)  # Second occurrence (EST)
result_nat2   = ambiguous_time.dt.tz_localize("America/New_York",
                                               ambiguous="NaT")

print("\nFall back (2024-11-03 01:30 Eastern):")
print(f"  ambiguous=True (first/EDT):  {result_first.iloc[0]}")
print(f"  ambiguous=False (second/EST):{result_second.iloc[0]}")
print(f"  ambiguous='NaT':             {result_nat2.iloc[0]}")
```

**Recommended pipeline approach:** Use `ambiguous="NaT"` and `nonexistent="NaT"` in all automated pipelines. NaT values produced this way are then handled as missing data — inspect them and decide whether to shift or discard. Never use `ambiguous="raise"` in a pipeline that processes production data — it will crash the moment DST transition dates are encountered.

#### A Complete Timezone Pipeline

```python
def align_to_utc(df, timestamp_col, region_col, tz_map,
                  ambiguous="NaT", nonexistent="NaT"):
    """
    Localize a naive timestamp column to UTC, using region-specific timezones.

    Parameters
    ----------
    df : pd.DataFrame
    timestamp_col : str
        Column containing naive timestamps.
    region_col : str
        Column containing region identifiers.
    tz_map : dict
        {region: timezone_string} mapping.
    ambiguous, nonexistent : str
        Handling for DST edge cases. Default 'NaT' for safe pipeline operation.

    Returns
    -------
    pd.DataFrame
        With a new 'timestamp_utc' column. Reports DST issues found.
    """
    df_out = df.copy()
    utc_series = pd.Series(pd.NaT, index=df_out.index, dtype="datetime64[ns, UTC]")

    dst_issues = 0
    for region, tz_str in tz_map.items():
        mask = df_out[region_col] == region
        if not mask.any():
            continue

        localized = (
            df_out.loc[mask, timestamp_col]
            .dt.tz_localize(tz_str, ambiguous=ambiguous, nonexistent=nonexistent)
            .dt.tz_convert("UTC")
        )
        dst_issues += localized.isna().sum() - df_out.loc[mask, timestamp_col].isna().sum()
        utc_series.loc[mask] = localized

    df_out["timestamp_utc"] = utc_series

    if dst_issues > 0:
        print(f"  ⚠ {dst_issues} timestamps became NaT due to DST edge cases")

    return df_out


transactions_utc = align_to_utc(
    transactions.drop(columns=["timestamp_utc","timestamp_london","timestamp_sydney"],
                       errors="ignore"),
    timestamp_col = "timestamp_local",
    region_col    = "region",
    tz_map        = REGION_TIMEZONES
)

print(f"UTC alignment complete: {transactions_utc['timestamp_utc'].notna().sum()} "
      f"of {len(transactions_utc)} rows successfully localized")
```

---

### 22.3 Business Day Arithmetic

Calendar-day arithmetic is straightforward — subtract two dates and count days. Business-day arithmetic requires knowing which days are weekends and which are holidays, and none of that is embedded in timestamps.

#### Adding and Subtracting Business Days

```python
# pd.offsets.BDay() — one business day
today     = pd.Timestamp("2024-03-15")    # Friday
next_bday = today + pd.offsets.BDay(1)    # Monday March 18
prev_bday = today - pd.offsets.BDay(1)    # Thursday March 14

print(f"Today (Friday):   {today.strftime('%A %Y-%m-%d')}")
print(f"+1 business day:  {next_bday.strftime('%A %Y-%m-%d')}")
print(f"-1 business day:  {prev_bday.strftime('%A %Y-%m-%d')}")

# Apply to a Series of timestamps
open_dates = pd.Series([
    pd.Timestamp("2024-03-14"),    # Thursday
    pd.Timestamp("2024-03-15"),    # Friday
    pd.Timestamp("2024-03-16"),    # Saturday
    pd.Timestamp("2024-03-17"),    # Sunday
    pd.Timestamp("2024-03-18"),    # Monday
])

# Deadline: 5 business days after opening
deadlines = open_dates + pd.offsets.BDay(5)
comparison = pd.DataFrame({
    "open_date":    open_dates,
    "open_weekday": open_dates.dt.day_name(),
    "deadline":     deadlines,
    "deadline_day": deadlines.dt.day_name(),
})
print("\n5 business day deadlines:")
print(comparison.to_string(index=False))
```

#### Counting Business Days Between Dates: `np.busday_count()`

```python
# Count business days between two dates
start = np.datetime64("2024-03-15")    # Friday
end   = np.datetime64("2024-03-25")    # Monday (next week)

calendar_days = (pd.Timestamp(end) - pd.Timestamp(start)).days
business_days = np.busday_count(start, end)

print(f"From {start} to {end}:")
print(f"  Calendar days:  {calendar_days}")
print(f"  Business days:  {business_days}")    # 7 (Mon-Fri of week 1, Mon of week 2)
```

#### Custom Business Day Calendars with Holidays

The built-in `BDay()` only excludes weekends. For SLA calculations, you typically need to exclude public holidays as well:

```python
from pandas.tseries.holiday import (
    AbstractHolidayCalendar, Holiday, nearest_workday,
    USFederalHolidayCalendar
)
from pandas.tseries.offsets import CustomBusinessDay

# Option 1: Built-in US Federal Holiday Calendar
us_holidays = USFederalHolidayCalendar()
us_bday     = CustomBusinessDay(calendar=us_holidays)

# A ticket opened the day before Thanksgiving and resolved 2 business days later
thanksgiving_eve = pd.Timestamp("2024-11-27")
resolved         = thanksgiving_eve + 2 * us_bday
print(f"Opened:   {thanksgiving_eve.strftime('%A %Y-%m-%d')}")
print(f"Resolved: {resolved.strftime('%A %Y-%m-%d')}  "
      f"(2 US business days later, skipping Thanksgiving & weekend)")

# Option 2: Custom calendar for a specific country
# (install the 'holidays' library: pip install holidays)
try:
    import holidays as hdays

    # Canadian federal holidays for 2024
    ca_holidays_2024 = hdays.Canada(years=2024)
    ca_holiday_dates = [pd.Timestamp(d) for d in ca_holidays_2024.keys()]

    ca_bday = CustomBusinessDay(holidays=ca_holiday_dates)
    print(f"\nCanadian business days in our transaction period:")
    date_range = pd.date_range("2024-01-01", "2024-01-15", freq=ca_bday)
    for d in date_range:
        print(f"  {d.strftime('%A %Y-%m-%d')}")

except ImportError:
    print("\n(Install 'holidays' library for country-specific holiday calendars)")
    print("  pip install holidays")
```

#### SLA Compliance Calculation

A practical application: computing whether support tickets were resolved within a service level agreement (SLA):

```python
rng = np.random.default_rng(42)
n   = 100

# Support ticket dataset
support_tickets = pd.DataFrame({
    "ticket_id":     [f"TKT-{i:04d}" for i in range(n)],
    "created_at":    pd.date_range("2024-01-02", periods=n, freq="h"),
    "resolved_at":   pd.date_range("2024-01-02", periods=n, freq="h") +
                     pd.to_timedelta(rng.integers(2, 200, n), unit="h"),
    "priority":      rng.choice(["P1","P2","P3"], n, p=[0.15,0.35,0.50]),
})

# SLA targets by priority (business hours to resolve)
SLA_TARGETS = {"P1": 4, "P2": 24, "P3": 72}

def compute_business_hours(start_ts, end_ts, bday_offset):
    """
    Compute business hours between two timestamps.
    Simplified: counts business days × 8 hours.
    """
    if pd.isna(start_ts) or pd.isna(end_ts):
        return None

    # Normalize to dates for business day counting
    start_date = np.datetime64(start_ts.date())
    end_date   = np.datetime64(end_ts.date())

    bdays = np.busday_count(start_date, end_date)

    # Add partial day hours
    start_hour  = start_ts.hour
    end_hour    = end_ts.hour
    hours_start = max(0, 17 - start_hour)   # Hours remaining in first workday (9-17)
    hours_end   = max(0, end_hour - 9)       # Hours elapsed on final workday

    if bdays == 0:
        return max(0, end_hour - start_hour)
    return hours_start + (bdays - 1) * 8 + hours_end


# Count business days (simplified: calendar days × 5/7 approximation)
support_tickets["calendar_hours"] = (
    support_tickets["resolved_at"] - support_tickets["created_at"]
).dt.total_seconds() / 3600

support_tickets["business_days"] = support_tickets.apply(
    lambda row: np.busday_count(
        np.datetime64(row["created_at"].date()),
        np.datetime64(row["resolved_at"].date())
    ),
    axis=1
)

# SLA compliance
support_tickets["sla_target_bdays"] = support_tickets["priority"].map(
    {"P1": 0.5, "P2": 3, "P3": 9}    # Business days equivalent of P1=4h, P2=24h, P3=72h
)

support_tickets["sla_met"] = (
    support_tickets["business_days"] <= support_tickets["sla_target_bdays"]
)

# Summary
print("SLA Compliance Report:")
print("=" * 50)
sla_summary = (
    support_tickets
    .groupby("priority")
    .agg(
        total         = ("ticket_id",   "count"),
        sla_met       = ("sla_met",     "sum"),
        avg_bdays     = ("business_days","mean"),
    )
    .assign(compliance_pct=lambda x: (x["sla_met"] / x["total"] * 100).round(1))
    .round({"avg_bdays": 1})
)
print(sla_summary.to_string())
```

---

### 22.4 Time-Series Resampling and Aggregation

Resampling changes the frequency of a time-indexed dataset. **Downsampling** aggregates fine-grained data to coarser intervals (daily → weekly → monthly). **Upsampling** fills in missing intervals at a finer frequency (monthly → daily with interpolation).

#### Setting Up a Time-Indexed DataFrame

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
rng = np.random.default_rng(42)

# Daily transaction totals over two years
daily_dates   = pd.date_range("2022-01-01", "2023-12-31", freq="D")
daily_revenue = pd.Series(
    # Trend: growing base with weekly seasonality and noise
    (np.arange(len(daily_dates)) * 50 +          # Upward trend
     50000 +                                       # Baseline
     8000 * np.sin(2 * np.pi * np.arange(len(daily_dates)) / 7) +  # Weekly cycle
     rng.normal(0, 3000, len(daily_dates))),       # Random noise
    index=daily_dates,
    name="revenue"
)

# Ensure no negative values
daily_revenue = daily_revenue.clip(lower=0)

print(f"Daily series: {len(daily_revenue)} observations")
print(f"Date range: {daily_revenue.index[0].date()} to {daily_revenue.index[-1].date()}")
print(f"\nAnnual stats:")
for year in [2022, 2023]:
    yr = daily_revenue[str(year)]
    print(f"  {year}: mean=${yr.mean():,.0f}, total=${yr.sum():,.0f}")
```

#### Downsampling: Aggregating to Coarser Frequencies

```python
# Resample to different frequencies
weekly    = daily_revenue.resample("W").sum()        # Weekly total
monthly   = daily_revenue.resample("MS").sum()       # Monthly total (Month Start)
quarterly = daily_revenue.resample("QS").sum()       # Quarterly total (Quarter Start)

print("Frequency comparison — first 6 periods of each:")
print(f"\nWeekly (W):")
print(weekly.head(6).apply(lambda x: f"${x:,.0f}").to_string())

print(f"\nMonthly (MS):")
print(monthly.head(6).apply(lambda x: f"${x:,.0f}").to_string())

print(f"\nQuarterly (QS):")
print(quarterly.head(6).apply(lambda x: f"${x:,.0f}").to_string())
```

**Common frequency aliases:**

| Alias | Frequency |
|---|---|
| `"D"` | Calendar day |
| `"B"` | Business day |
| `"W"` | Weekly (end on Sunday) |
| `"MS"` | Month start |
| `"M"` | Month end |
| `"QS"` | Quarter start |
| `"Q"` | Quarter end |
| `"YS"` or `"AS"` | Year start |
| `"h"` | Hourly |
| `"min"` or `"T"` | Minute |

#### Applying Multiple Aggregations

```python
# Multiple statistics from a single resample
monthly_stats = daily_revenue.resample("MS").agg(
    total  = "sum",
    mean   = "mean",
    std    = "std",
    min    = "min",
    max    = "max",
    count  = "count"
).round(0)

print("\nMonthly statistics:")
print(monthly_stats.head(8).to_string())
```

#### Upsampling: Filling Missing Intervals

```python
# Start from monthly data and upsample to daily
monthly_totals = pd.Series(
    [420000, 385000, 512000, 498000, 531000, 476000],
    index=pd.date_range("2024-01-01", periods=6, freq="MS")
)

# Upsample to daily — creates NaN for all non-month-start dates
daily_upsampled = monthly_totals.resample("D").asfreq()

print(f"Monthly count: {len(monthly_totals)}")
print(f"Daily count:   {len(daily_upsampled)}")
print(f"NaN values:    {daily_upsampled.isna().sum()}")

# Fill strategies
daily_ffill       = daily_upsampled.ffill()          # Forward fill
daily_interpolate = daily_upsampled.interpolate()    # Linear interpolation

# Visualize the comparison
fig, ax = plt.subplots(figsize=(12, 5))
ax.scatter(monthly_totals.index, monthly_totals.values,
           color="black", zorder=5, label="Monthly actuals", s=60)
ax.plot(daily_ffill.index, daily_ffill.values,
        color="steelblue", linewidth=1.5, label="Forward fill", alpha=0.8)
ax.plot(daily_interpolate.index, daily_interpolate.values,
        color="tomato", linewidth=1.5, linestyle="--",
        label="Interpolated", alpha=0.8)
ax.yaxis.set_major_formatter(
    plt.matplotlib.ticker.FuncFormatter(lambda y, _: f"${y/1000:.0f}K")
)
ax.set_title("Upsampling Monthly Revenue to Daily\nForward Fill vs. Interpolation")
ax.legend()
plt.tight_layout()
plt.savefig("outputs/upsampling_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
```

#### Resampling a DataFrame with Multiple Columns

```python
# Daily transactions with amount and region
daily_txn = pd.DataFrame({
    "amount":   rng.lognormal(7.5, 0.5, len(daily_dates)),
    "quantity": rng.integers(1, 10, len(daily_dates)),
    "region":   rng.choice(["East","West","North","South"], len(daily_dates)),
}, index=daily_dates)

# Resample with different functions per column
monthly_txn = daily_txn.resample("MS").agg(
    total_amount   = ("amount",   "sum"),
    avg_amount     = ("amount",   "mean"),
    total_qty      = ("quantity", "sum"),
    # Most common region each month — mode from a groupby
)

# For categorical columns: use groupby + resample combination
region_monthly = (
    daily_txn
    .groupby([pd.Grouper(freq="MS"), "region"])["amount"]
    .sum()
    .unstack("region")
    .fillna(0)
)
region_monthly.columns.name = None

print("\nMonthly revenue by region (first 4 months):")
print(region_monthly.head(4).applymap(lambda x: f"${x:,.0f}").to_string())
```

---

### 22.5 Rolling and Expanding Window Functions

Rolling and expanding windows are the primary tools for creating **temporal features** — statistics computed over a trailing window that give a model context about what has been happening recently.

#### `df.rolling()` — Sliding Window Statistics

```python
# 7-day rolling average and standard deviation
rolling_7  = daily_revenue.rolling(window=7)
rolling_30 = daily_revenue.rolling(window=30)

daily_revenue_df = pd.DataFrame({
    "revenue":      daily_revenue,
    "ma_7":         rolling_7.mean(),
    "ma_30":        rolling_30.mean(),
    "std_30":       rolling_30.std(),
    "min_30":       rolling_30.min(),
    "max_30":       rolling_30.max(),
})

print("Rolling statistics (first 35 rows shown from day 30):")
print(daily_revenue_df.iloc[28:35].round(0).to_string())
```

> **The warm-up period:** The first `window - 1` values of a rolling computation are NaN because there are not enough preceding observations to fill the window. A 30-day rolling mean produces 29 NaN values at the start. For feature engineering, either use `min_periods=1` (compute with whatever data is available) or accept the NaN values and drop the warm-up rows from the training set.

```python
# min_periods=1: compute even with partial windows
daily_revenue_df["ma_30_partial"] = daily_revenue.rolling(window=30, min_periods=1).mean()

# Compare
print(f"\nNaN count with default min_periods: "
      f"{daily_revenue_df['ma_30'].isna().sum()}")
print(f"NaN count with min_periods=1:       "
      f"{daily_revenue_df['ma_30_partial'].isna().sum()}")
```

#### Rolling Window on a DataFrame Column

```python
# Apply rolling on a DataFrame with proper time index
txn_sorted = daily_txn.sort_index()

txn_sorted["rolling_7d_revenue"]  = txn_sorted["amount"].rolling("7D").mean()
txn_sorted["rolling_30d_revenue"] = txn_sorted["amount"].rolling("30D").mean()
txn_sorted["rolling_30d_std"]     = txn_sorted["amount"].rolling("30D").std()

# Time-based windows ("7D", "30D") use the index directly — no fixed row count
# This handles irregular time series correctly (missing days do not distort the window)
print("\nTime-based rolling vs. row-based rolling:")
print("  '7D' means the last 7 calendar days of data, not the last 7 rows.")
print("  Use time-based windows for irregular time series to get correct windows.")
```

#### Visualizing Rolling Statistics

```python
fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

# Revenue with moving averages
axes[0].plot(daily_revenue.index, daily_revenue.values,
             color="lightblue", linewidth=0.8, alpha=0.7, label="Daily revenue")
axes[0].plot(daily_revenue_df["ma_7"].index, daily_revenue_df["ma_7"],
             color="steelblue", linewidth=2, label="7-day MA")
axes[0].plot(daily_revenue_df["ma_30"].index, daily_revenue_df["ma_30"],
             color="navy", linewidth=2.5, label="30-day MA")
axes[0].yaxis.set_major_formatter(
    plt.matplotlib.ticker.FuncFormatter(lambda y, _: f"${y:,.0f}")
)
axes[0].set_title("Revenue with Rolling Moving Averages")
axes[0].legend()

# Rolling standard deviation (volatility)
axes[1].fill_between(daily_revenue_df["std_30"].index,
                     daily_revenue_df["std_30"],
                     color="tomato", alpha=0.4, label="30-day rolling std dev")
axes[1].plot(daily_revenue_df["std_30"].index, daily_revenue_df["std_30"],
             color="tomato", linewidth=1.5)
axes[1].yaxis.set_major_formatter(
    plt.matplotlib.ticker.FuncFormatter(lambda y, _: f"${y:,.0f}")
)
axes[1].set_title("Revenue Volatility (30-Day Rolling Std Dev)")
axes[1].legend()

plt.tight_layout()
plt.savefig("outputs/rolling_statistics.png", dpi=150, bbox_inches="tight")
plt.show()
```

#### `df.expanding()` — Cumulative Statistics

An expanding window grows from the start to the current observation — equivalent to "all data up to this point":

```python
# Expanding (cumulative) statistics
daily_revenue_df["cum_mean"]  = daily_revenue.expanding().mean()
daily_revenue_df["cum_total"] = daily_revenue.expanding().sum()

print("Expanding statistics (last 5 rows):")
print(daily_revenue_df[["revenue","cum_mean","cum_total"]].tail(5).round(0).to_string())
```

Expanding statistics are useful for cumulative KPIs ("total revenue to date", "all-time average order value") and for computing running benchmarks.

#### `df.shift()` — Lag Features

**Lag features** are the values of a variable at previous time points. They are one of the most important inputs to time-series machine learning models because they allow the model to learn how the current value relates to its own recent history:

```python
# Lag features: revenue at previous time points
daily_revenue_df["lag_1d"]  = daily_revenue.shift(1)    # Yesterday's revenue
daily_revenue_df["lag_7d"]  = daily_revenue.shift(7)    # Same day last week
daily_revenue_df["lag_30d"] = daily_revenue.shift(30)   # Same day last month

# Lead features (future values — only valid for targets, not features in live models)
daily_revenue_df["lead_7d"] = daily_revenue.shift(-7)   # Revenue 7 days from now

# Month-over-month change
daily_revenue_df["mom_change"] = (
    (daily_revenue - daily_revenue.shift(30)) / daily_revenue.shift(30) * 100
)

print("Lag features (sample from day 35):")
cols = ["revenue","lag_1d","lag_7d","lag_30d","mom_change"]
print(daily_revenue_df[cols].iloc[32:37].round(1).to_string())
```

---

### 22.6 Datetime Feature Engineering

Machine learning models cannot directly use datetime values — they require numeric inputs. Datetime feature engineering transforms raw timestamps into numeric features that capture the information a model can learn from.

#### Simple Extraction Features

```python
rng = np.random.default_rng(42)
n   = 1000

# Customer event dataset with timestamps
events = pd.DataFrame({
    "customer_id": rng.integers(1001, 1101, n),
    "event_time":  pd.date_range("2023-01-01", periods=n, freq="h"),
    "purchase":    rng.choice([0, 1], n, p=[0.7, 0.3]),
    "amount":      np.where(rng.random(n) < 0.3, rng.lognormal(7, 0.5, n), 0),
})

# Direct extraction features
events["year"]        = events["event_time"].dt.year
events["month"]       = events["event_time"].dt.month
events["day"]         = events["event_time"].dt.day
events["hour"]        = events["event_time"].dt.hour
events["day_of_week"] = events["event_time"].dt.dayofweek    # 0=Mon, 6=Sun
events["quarter"]     = events["event_time"].dt.quarter
events["is_weekend"]  = (events["event_time"].dt.dayofweek >= 5).astype(int)
events["is_month_end"]= events["event_time"].dt.is_month_end.astype(int)
```

#### Cyclical Encoding: Sine and Cosine Features

A naive numeric encoding of `month` treats December (12) and January (1) as far apart when they are actually adjacent on the calendar. **Cyclical encoding** maps circular features onto a unit circle using sine and cosine, so the model sees 12 and 1 as neighbors:

$$\text{month\_sin} = \sin\left(\frac{2\pi \cdot \text{month}}{12}\right), \quad \text{month\_cos} = \cos\left(\frac{2\pi \cdot \text{month}}{12}\right)$$

```python
def cyclical_encode(series, period):
    """
    Encode a cyclical variable as sine and cosine components.

    Parameters
    ----------
    series : pd.Series
        The cyclical variable (e.g., month 1-12, hour 0-23).
    period : int
        The full cycle length (12 for months, 24 for hours, 7 for weekdays).

    Returns
    -------
    tuple of (pd.Series, pd.Series)
        (sin_component, cos_component)
    """
    angle = 2 * np.pi * series / period
    return np.sin(angle), np.cos(angle)


# Encode month, hour, and day of week cyclically
events["month_sin"], events["month_cos"] = cyclical_encode(events["month"], 12)
events["hour_sin"],  events["hour_cos"]  = cyclical_encode(events["hour"],  24)
events["dow_sin"],   events["dow_cos"]   = cyclical_encode(events["day_of_week"], 7)

# Visualize: cyclical encoding preserves adjacency
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Raw month number — December and January appear far apart
axes[0].scatter(range(1, 13), [0]*12, s=200,
                c=range(1, 13), cmap="hsv")
for m in range(1, 13):
    axes[0].annotate(str(m), (m, 0.02), ha="center")
axes[0].set_title("Raw Month Number\n(Dec=12 and Jan=1 appear far apart)")
axes[0].set_xlabel("Month")
axes[0].set_yticks([])

# Cyclical encoding — December and January are neighbors on the circle
sin_vals, cos_vals = cyclical_encode(pd.Series(range(1, 13)), 12)
axes[1].scatter(cos_vals, sin_vals, s=200, c=range(1, 13), cmap="hsv")
for m, (x, y) in enumerate(zip(cos_vals, sin_vals), start=1):
    axes[1].annotate(str(m), (x + 0.05, y + 0.05), fontsize=9)
axes[1].set_title("Cyclical Encoding\n(Dec=12 and Jan=1 are neighbors)")
axes[1].set_xlabel("cos(month)")
axes[1].set_ylabel("sin(month)")
axes[1].set_aspect("equal")
axes[1].axhline(0, color="grey", linewidth=0.5)
axes[1].axvline(0, color="grey", linewidth=0.5)

plt.suptitle("Cyclical Encoding Preserves Calendar Adjacency", fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig("outputs/cyclical_encoding.png", dpi=150, bbox_inches="tight")
plt.show()
```

#### Holiday Indicators

```python
try:
    import holidays as hdays

    ca_holidays = hdays.Canada(years=[2023, 2024])

    events["is_holiday"] = events["event_time"].dt.date.apply(
        lambda d: int(d in ca_holidays)
    )
    events["days_to_holiday"] = events["event_time"].apply(
        lambda ts: min(
            [(h_date - ts.date()).days for h_date in ca_holidays.keys()
             if (h_date - ts.date()).days >= 0],
            default=np.nan
        )
    )

    print(f"Holiday indicators added:")
    print(f"  Events on holidays: {events['is_holiday'].sum()}")

except ImportError:
    # Fallback: mark weekends as a proxy for low-activity periods
    events["is_holiday"] = events["is_weekend"]
    print("(holidays library not installed — using weekend as proxy)")
```

#### Days Since Reference Events

"Recency" features measure how long ago a key event occurred:

```python
# Reference dates (could come from customer registration, first purchase, etc.)
reference_date = pd.Timestamp("2023-01-01")
today          = pd.Timestamp("2024-01-01")

events["days_since_ref"]   = (events["event_time"] - reference_date).dt.days
events["days_until_year_end"] = (pd.Timestamp("2023-12-31") - events["event_time"]).dt.days.clip(0)
```

#### Building a Complete Customer Churn Feature Set

Combining all techniques to create a temporal feature matrix suitable for a churn prediction model:

```python
def build_customer_temporal_features(events_df, customer_id_col="customer_id",
                                      timestamp_col="event_time",
                                      amount_col="amount"):
    """
    Build a per-customer temporal feature matrix from an events DataFrame.

    Parameters
    ----------
    events_df : pd.DataFrame
        Long-format event data with one row per event.
    customer_id_col, timestamp_col, amount_col : str
        Column names.

    Returns
    -------
    pd.DataFrame
        Wide-format feature matrix, one row per customer.
    """
    df = events_df.copy().sort_values([customer_id_col, timestamp_col])

    # ── Per-customer aggregate features ──────────────────────────
    agg_features = df.groupby(customer_id_col).agg(
        first_event       = (timestamp_col, "min"),
        last_event        = (timestamp_col, "max"),
        n_events          = (timestamp_col, "count"),
        total_amount      = (amount_col,    "sum"),
        avg_amount        = (amount_col,    "mean"),
        std_amount        = (amount_col,    lambda x: x.std() if len(x) > 1 else 0),
        n_purchases       = ("purchase",    "sum") if "purchase" in df.columns else
                            (amount_col,    lambda x: (x > 0).sum()),
    ).reset_index()

    # ── Recency and tenure ────────────────────────────────────────
    analysis_date = df[timestamp_col].max()

    agg_features["tenure_days"] = (
        analysis_date - agg_features["first_event"]
    ).dt.days

    agg_features["recency_days"] = (
        analysis_date - agg_features["last_event"]
    ).dt.days

    agg_features["purchase_frequency"] = np.where(
        agg_features["tenure_days"] > 0,
        agg_features["n_purchases"] / (agg_features["tenure_days"] / 30),
        0
    )

    # ── Time-of-day preference ─────────────────────────────────────
    hour_features = (
        df.assign(hour=df[timestamp_col].dt.hour)
        .groupby(customer_id_col)["hour"]
        .agg(
            preferred_hour=lambda x: x.mode()[0] if len(x) > 0 else 12,
            pct_business_hours=lambda x: ((x >= 9) & (x <= 17)).mean()
        )
        .reset_index()
    )

    # ── Day-of-week preference ─────────────────────────────────────
    dow_features = (
        df.assign(dow=df[timestamp_col].dt.dayofweek)
        .groupby(customer_id_col)["dow"]
        .agg(pct_weekend=lambda x: (x >= 5).mean())
        .reset_index()
    )

    # ── Month-of-year preference ───────────────────────────────────
    month_features = (
        df.assign(month=df[timestamp_col].dt.month)
        .groupby(customer_id_col)["month"]
        .agg(
            preferred_month=lambda x: x.mode()[0] if len(x) > 0 else 6
        )
        .reset_index()
    )

    # ── Merge all features ─────────────────────────────────────────
    feature_matrix = (
        agg_features
        .merge(hour_features,  on=customer_id_col, how="left")
        .merge(dow_features,   on=customer_id_col, how="left")
        .merge(month_features, on=customer_id_col, how="left")
    )

    # ── Cyclical encoding for time preferences ─────────────────────
    feature_matrix["preferred_hour_sin"], feature_matrix["preferred_hour_cos"] = \
        cyclical_encode(feature_matrix["preferred_hour"],  24)
    feature_matrix["preferred_month_sin"], feature_matrix["preferred_month_cos"] = \
        cyclical_encode(feature_matrix["preferred_month"], 12)

    # Drop raw datetime columns — models need numerics
    feature_matrix = feature_matrix.drop(
        columns=["first_event", "last_event", "preferred_hour", "preferred_month"]
    )

    return feature_matrix


customer_features = build_customer_temporal_features(events)
print(f"Customer feature matrix: {customer_features.shape}")
print(f"\nFeature columns ({customer_features.shape[1]}):")
for col in customer_features.columns:
    print(f"  {col:<35} {str(customer_features[col].dtype)}")

print(f"\nSample customer features:")
print(customer_features.head(3).round(3).T.to_string())
```

---

### Chapter Summary

This chapter has built the complete toolkit for professional datetime work:

- **The datetime hierarchy** has three types: Python `datetime`, Pandas `Timestamp`, and NumPy `datetime64`. All three are interoperable. The critical distinction is timezone-naive vs. timezone-aware — mixing them in operations is a common source of silent bugs.
- **The UTC-first pattern:** always store timestamps in UTC; convert to local time only for display. Use `.dt.tz_localize()` to assign timezone context to naive datetimes, then `.dt.tz_convert("UTC")` to standardize.
- **DST edge cases** — the nonexistent spring-forward hour and the ambiguous fall-back hour — are handled with `nonexistent="NaT"` and `ambiguous="NaT"` in production pipelines. NaT values are then handled as missing data.
- **Business-day arithmetic** uses `pd.offsets.BDay()` for addition/subtraction and `np.busday_count()` for counting. `CustomBusinessDay` adds country-specific holiday calendars.
- **Resampling** with `df.resample()` aggregates time-indexed data to different frequencies. Downsampling produces coarser aggregates; upsampling with `.ffill()` or `.interpolate()` fills gaps.
- **Rolling windows** produce sliding-window statistics for temporal features. `min_periods=1` handles the warm-up period. Time-based windows (`"7D"`) handle irregular series correctly.
- **Lag features** with `df.shift()` are among the most predictive inputs to time-series models, encoding the relationship between a variable and its own recent history.
- **Datetime feature engineering** transforms raw timestamps into ML-compatible features: direct extraction (year, month, hour), cyclical encoding (sine/cosine for circular features), holiday indicators, and recency/tenure measures.

---

### Key Terms

**Timezone-naive datetime** — A datetime with no timezone information. `.tzinfo` is `None`.

**Timezone-aware datetime** — A datetime with explicit timezone information. Enables correct cross-timezone arithmetic.

**UTC (Coordinated Universal Time)** — The global time reference standard. All aware datetimes should be stored in UTC and converted for display.

**`.dt.tz_localize()`** — Assigns a timezone to a naive datetime Series without shifting the wall clock time.

**`.dt.tz_convert()`** — Converts an aware datetime Series from one timezone to another, adjusting the time value.

**DST (Daylight Saving Time)** — Seasonal clock adjustment. Creates nonexistent hours (spring) and ambiguous hours (fall).

**`pd.offsets.BDay()`** — Pandas business day offset. Skips weekends in date arithmetic.

**`np.busday_count()`** — Counts business days between two dates.

**`CustomBusinessDay`** — A business day offset that excludes specified holidays.

**`df.resample()`** — GroupBy for time-indexed data. Groups observations by time interval and applies aggregation functions.

**Downsampling** — Aggregating fine-grained time series to coarser frequency (daily → monthly).

**Upsampling** — Generating more frequent time points from sparse data, filling with forward fill or interpolation.

**`df.rolling(window)`** — Applies a function over a sliding window of fixed size.

**`df.expanding()`** — Applies a function over an expanding window from the series start to the current position.

**`df.shift(n)`** — Shifts a column by n periods, creating lag (positive n) or lead (negative n) features.

**Cyclical encoding** — Representing a circular variable (month, hour, day of week) as sine and cosine components so that the model sees adjacent values as near each other.

**Lag feature** — A feature representing the value of a variable at a previous time point. Captures temporal autocorrelation.

---

### Review Questions

1. A global transaction dataset has timestamps stored as naive datetimes, with a "region" column indicating where each transaction occurred. Describe the full pipeline needed to align all timestamps to UTC.
2. A customer's support ticket was opened at 11:30 PM on a Thursday and resolved at 9:15 AM the following Monday. How many business hours did resolution take? How would you compute this in Pandas?
3. What is the "warm-up period" problem in rolling window calculations, and what are the two ways to handle it? When is each approach appropriate?
4. Explain why a raw numeric encoding of `hour` (0–23) is a poor ML feature, and how cyclical encoding fixes the problem. Draw a conceptual diagram of the encoding.
5. `df.resample("MS").sum()` and `df.groupby(df.index.to_period("M")).sum()` both produce monthly totals. What is the practical difference, and when would you choose each?
6. A rolling 30-day standard deviation of revenue suddenly spikes. What could cause this, and how would you investigate?

---

### Exercises

**Exercise 22.1 — Timezone Pipeline**

Create a dataset of 500 transactions with naive timestamps and a "source_region" column containing values from US/Eastern, US/Pacific, UK, and Japan. Build and apply `align_to_utc()` with appropriate timezone mappings. Verify that:
1. All resulting timestamps are UTC-aware
2. The count of NaT values (DST issues) is documented
3. A sample of 5 rows shows the correct UTC offset for each region

**Exercise 22.2 — SLA Compliance Report**

Using the `support_tickets` dataset from section 22.3, build a comprehensive SLA compliance report that:
1. Computes business days to resolution for each ticket
2. Computes SLA compliance (met / missed) for each priority tier
3. Identifies the week with the worst SLA compliance
4. Plots compliance rates over time as a line chart

**Exercise 22.3 — Resample and Compare**

Using the daily revenue series from section 22.4:
1. Resample to weekly, monthly, and quarterly frequencies
2. For each frequency, compute: total, mean, and rolling 3-period moving average
3. Plot all three frequencies on separate panels with moving averages overlaid
4. Write a Markdown paragraph explaining what each frequency reveals that the others do not

**Exercise 22.4 — Window Feature Engineering**

Using the daily revenue series, create all of the following temporal features:
1. 7-day, 14-day, and 30-day rolling means
2. 30-day rolling standard deviation (volatility)
3. 7-day and 30-day lag values
4. Week-over-week and month-over-month percentage change
5. Cumulative total and cumulative mean

Produce a visualization panel with 4 subplots showing: the raw series, the rolling means, the volatility, and the lag-based changes.

**Exercise 22.5 — Complete Temporal Feature Matrix**

Apply `build_customer_temporal_features()` to the events dataset from section 22.6. Then:
1. Add rolling 7-day and 30-day revenue features per customer (requires groupby + rolling)
2. Add a "days since last purchase" feature
3. Add cyclical encoding for preferred day of week
4. Produce a column manifest for the complete feature matrix

---

### Challenge Problem

**Exercise 22.6 — Time-Series Cross-Validation Split**

When building models on time-series data, random train/test splits are invalid — they allow the model to "see the future" during training. Instead, use **time-series cross-validation**, where each fold trains on all data before a cutoff and tests on the next period.

Write a function `time_series_cv_splits(df, date_col, n_folds=5, test_size_days=30)` that:

1. Sorts the DataFrame by `date_col`
2. Creates `n_folds` splits where:
   - Each training set contains all data before the split date
   - Each test set contains the next `test_size_days` of data after the split date
   - Split dates are evenly spaced across the date range
3. Yields `(train_df, test_df, split_date)` tuples
4. Prints a summary table showing each fold's train size, test size, and date range

Apply your function to the events dataset, and for each fold, compute the mean daily revenue in the training set vs. the test set. Plot these comparisons to visualize how the "future" test set differs from the training window.

*Time-series cross-validation is the correct evaluation framework for all models that will be deployed to predict future events. It appears directly in Section 5 when evaluating time-sensitive models, and it is the standard used in production ML systems for forecasting and customer behavior models.*

---

> **Looking Ahead:** Chapter 23 addresses the most common real-world data delivery format — Excel — and the most common real-world data integration challenge: combining data from multiple source systems that were not designed to work together. Every analyst who works in a corporate environment has encountered a 12-sheet Excel workbook where each sheet has a slightly different column structure. Chapter 23 gives you the tools to handle it systematically.

---

*Chapter 22 of 26 — Section 4: Data Wrangling Deep Dive*
*Next: Chapter 23 — Working with Excel and Multi-Source Data*
