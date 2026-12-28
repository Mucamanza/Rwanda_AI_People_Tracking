"""Time-based reports (hourly, every 15 minutes, ...) from a *_counts.csv file.

Usage:
    python reports.py outputs/Kigali_counts.csv
    python reports.py outputs/Kigali_counts.csv --interval 15
    python reports.py outputs/Kigali_counts.csv --start-time "2026-12-28 08:00"
"""
import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd

from tracker_core import classes_in_csv, normalise_legacy_csv

INTERVALS = [1, 5, 15, 30, 60]   # minutes


def parse_start_time(text):
    """Parse 'YYYY-MM-DD HH:MM' (or with seconds); None stays None."""
    if not text:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            pass
    raise ValueError(f"Use the format YYYY-MM-DD HH:MM, for example 2026-12-28 08:00 (got {text!r})")


def timestamps(df, start_time=None):
    """Clock time of each row.

    start_time, if given, is the clock time of the first frame and overrides
    any timestamp column. Older CSVs without timestamps start at midnight today.
    """
    if start_time is not None or "timestamp" not in df.columns:
        if start_time is None:
            start_time = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        return pd.Timestamp(start_time) + pd.to_timedelta(df["time_sec"], unit="s")
    return pd.to_datetime(df["timestamp"])


def period_report(df, interval_minutes=60, start_time=None):
    """Summarise a counts CSV per time period.

    For each class and period: IN, OUT and NET (IN - OUT) during that period,
    plus the highest and the average number of objects in the frame.
    Returns (report, classes). Periods without any frames are left out.
    """
    df = normalise_legacy_csv(df.copy())
    classes = classes_in_csv(df)
    if df.empty or not classes:
        return pd.DataFrame(), classes

    ts = timestamps(df, start_time)
    period = ts.dt.floor(f"{int(interval_minutes)}min")
    groups = df.assign(_period=period.values).groupby("_period", sort=True)

    report = pd.DataFrame(index=groups.size().index)
    for c in classes:
        for direction in ("in", "out"):
            cumulative = groups[f"{c}_{direction}"].last()   # counts are cumulative
            report[f"{c}_{direction}"] = cumulative.diff().fillna(cumulative).astype(int)
        report[f"{c}_net"] = report[f"{c}_in"] - report[f"{c}_out"]
        report[f"{c}_max_in_frame"] = groups[f"{c}_in_frame"].max().astype(int)
        report[f"{c}_avg_in_frame"] = groups[f"{c}_in_frame"].mean().round(1)

    starts = report.index
    ends = starts + pd.Timedelta(minutes=int(interval_minutes))
    report.insert(0, "period_start", starts.strftime("%Y-%m-%d %H:%M"))
    report.insert(1, "period_end", ends.strftime("%Y-%m-%d %H:%M"))
    report.insert(2, "frames", groups.size().values)
    return report.reset_index(drop=True), classes


def busiest_periods(report, classes):
    """For each class, the period with the most crossings (IN + OUT)."""
    busiest = {}
    for c in classes:
        traffic = report[f"{c}_in"] + report[f"{c}_out"]
        if len(traffic) and traffic.max() > 0:
            i = int(traffic.idxmax())
            busiest[c] = (report.loc[i, "period_start"], report.loc[i, "period_end"],
                          int(traffic.max()))
    return busiest


def report_path(counts_csv, interval_minutes):
    counts_csv = Path(counts_csv)
    stem = counts_csv.stem.replace("_counts", "")
    return counts_csv.with_name(f"{stem}_report_{int(interval_minutes)}min.csv")


def print_report(report, classes, interval_minutes):
    table = pd.DataFrame({"Period": report["period_start"].str[11:] + "-"
                          + report["period_end"].str[11:]})
    for c in classes:
        table[f"{c} IN"] = report[f"{c}_in"]
        table[f"{c} OUT"] = report[f"{c}_out"]
        table[f"{c} max"] = report[f"{c}_max_in_frame"]
    print(f"\nREPORT PER {int(interval_minutes)} MINUTES")
    print(table.to_string(index=False))
    for c, (start, end, n) in busiest_periods(report, classes).items():
        print(f"Busiest for {c}: {start[11:]}-{end[11:]} ({n} crossings)")


def main():
    p = argparse.ArgumentParser(description="Time-based report from a *_counts.csv file")
    p.add_argument("csv", help="counts CSV, e.g. outputs/Kigali_counts.csv")
    p.add_argument("--interval", type=int, default=60,
                   help="period length in minutes (default: 60 = hourly)")
    p.add_argument("--start-time", default=None,
                   help='clock time of the first frame, e.g. "2026-12-28 08:00"')
    args = p.parse_args()

    try:
        start_time = parse_start_time(args.start_time)
    except ValueError as err:
        print("ERROR:", err)
        return
    df = pd.read_csv(args.csv)
    report, classes = period_report(df, args.interval, start_time)
    if report.empty:
        print("No data to report.")
        return
    out = report_path(args.csv, args.interval)
    report.to_csv(out, index=False)
    print_report(report, classes, args.interval)
    print("\nReport saved:", out)


if __name__ == "__main__":
    main()
