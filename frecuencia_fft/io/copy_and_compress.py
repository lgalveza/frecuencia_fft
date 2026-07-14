"""
copy_and_compress.py
--------------------
Copies files whose name contains a datetime stamp in the format
    <prefix>_YYYY_MM_DD_HHMMSS
e.g.  E7_2026_04_16_230502

Files are matched if their embedded timestamp falls within one or more
30-minute windows on any day in the requested date range, then compressed
into a single .zip archive.

Files whose names do NOT contain a recognisable timestamp are skipped
(with a warning).

Usage examples
--------------
python copy_and_compress.py 
--src C:/Proyectos/0_data/Data_E7 
--dst C:/Proyectos/0_data/Data_E7/old 
--date-from 2026-04-16 
--date-to 2026-04-16 
--windows  21:00 22:00 23:00 
# One time window per day, across a date range
python copy_and_compress.py \
    --src /path/to/source \
    --dst /path/to/destination \
    --date-from 2026-04-01 \
    --date-to   2026-04-30 \
    --windows   "23:05" \
    --output    backup.zip

# Multiple windows per day + recursive scan
python copy_and_compress.py 
    --src C:/Proyectos/0_data/Data_E7 
    --dst C:/Proyectos/0_data/Data_E7/old 
    --date-from 2026-04-16 
    --date-to   2026-04-16 
    --windows   "21:00" "22:00" "23:00" 
    --recursive 
    --output    backup.zip

Each --windows value is the START of a 30-minute slot (HH:MM).
Window is [start, start+30min) — start inclusive, end exclusive.
"""

import os
import re
import shutil
import zipfile
import argparse
from datetime import datetime, timedelta, date


# ── Filename timestamp parsing ────────────────────────────────────────────────

# Matches  ..._YYYY_MM_DD_HHMMSS  anywhere in the filename (stem or full name)
_TS_PATTERN = re.compile(
    r"(\d{4})_(\d{2})_(\d{2})_(\d{2})(\d{2})(\d{2})"
)


def extract_timestamp(filename: str) -> datetime | None:
    """
    Extracts the datetime embedded in a filename like 'E7_2026_04_16_230502'.
    Returns None if no matching pattern is found.
    """
    m = _TS_PATTERN.search(filename)
    if not m:
        return None
    year, month, day, hour, minute, second = (int(x) for x in m.groups())
    try:
        return datetime(year, month, day, hour, minute, second)
    except ValueError:
        return None          # e.g. invalid date components


# ── Core helpers ──────────────────────────────────────────────────────────────

def collect_files(src: str, recursive: bool) -> list[str]:
    """Returns a flat list of all file paths inside *src*."""
    if recursive:
        paths = []
        for root, _, files in os.walk(src):
            for f in files:
                paths.append(os.path.join(root, f))
        return paths
    return [
        os.path.join(src, f)
        for f in os.listdir(src)
        if os.path.isfile(os.path.join(src, f))
    ]


def build_windows(
    date_from: date,
    date_to: date,
    window_starts: list[tuple[int, int]],
    window_minutes: int = 30,
) -> list[tuple[datetime, datetime]]:
    """
    Returns a list of (window_start, window_end) pairs for every
    requested time slot on every day in [date_from, date_to].
    """
    windows = []
    current = date_from
    while current <= date_to:
        for h, m in window_starts:
            start = datetime(current.year, current.month, current.day, h, m)
            end   = start + timedelta(minutes=window_minutes)
            windows.append((start, end))
        current += timedelta(days=1)
    return windows


def file_in_any_window(
    ts: datetime,
    windows: list[tuple[datetime, datetime]],
) -> bool:
    return any(start <= ts < end for start, end in windows)


def filter_files(
    files: list[str],
    windows: list[tuple[datetime, datetime]],
) -> tuple[list[str], list[str]]:
    """
    Returns (matched, skipped).
    - matched : files whose filename timestamp falls in a window
    - skipped : files with no recognisable timestamp in their name
    """
    matched, skipped = [], []
    for f in files:
        fname = os.path.basename(f)
        ts = extract_timestamp(fname)
        if ts is None:
            skipped.append(f)
        elif file_in_any_window(ts, windows):
            matched.append(f)
    return matched, skipped


def copy_files(files: list[str], src: str, dst: str) -> list[str]:
    """Copies files preserving relative structure. Returns destination paths."""
    os.makedirs(dst, exist_ok=True)
    copied = []
    for f in files:
        rel       = os.path.relpath(f, src)
        dest_path = os.path.join(dst, rel)
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        shutil.copy2(f, dest_path)
        copied.append(dest_path)
    return copied


def compress_to_zip(files: list[str], base_dir: str, zip_path: str) -> None:
    """Creates a deflated .zip archive of *files* relative to *base_dir*."""
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            arcname = os.path.relpath(f, base_dir)
            zf.write(f, arcname)
    print(f"  Archive created : {zip_path}")


# ── CLI helpers ───────────────────────────────────────────────────────────────

def parse_date(value: str) -> date:
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            continue
    raise argparse.ArgumentTypeError(
        f"Cannot parse date '{value}'. Use YYYY-MM-DD."
    )


def parse_window_start(value: str) -> tuple[int, int]:
    try:
        h, m = value.split(":")
        return int(h), int(m)
    except Exception:
        raise argparse.ArgumentTypeError(
            f"Cannot parse time '{value}'. Use HH:MM (e.g. 08:00)."
        )


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Copy & compress files filtered by the datetime stamp in their filename.\n"
            "Expected filename format:  <prefix>_YYYY_MM_DD_HHMMSS[...]\n"
            "Example:                   E7_2026_04_16_230502.mp4\n\n"
            "Each --windows value is the START of a 30-minute slot (HH:MM)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--src",       required=True, help="Source folder to scan")
    parser.add_argument("--dst",       required=True, help="Destination folder for copies")
    parser.add_argument("--date-from", required=True, type=parse_date,
                        help="First day to include (YYYY-MM-DD)")
    parser.add_argument("--date-to",   required=True, type=parse_date,
                        help="Last day to include  (YYYY-MM-DD)")
    parser.add_argument("--windows",   required=True, nargs="+", type=parse_window_start,
                        metavar="HH:MM",
                        help="One or more 30-min window start times, e.g. 08:00 14:00")
    parser.add_argument("--recursive", action="store_true",
                        help="Also scan sub-folders inside --src")
    parser.add_argument("--output",    default="archive.zip",
                        help="Output .zip filename (default: archive.zip)")
    args = parser.parse_args()

    if args.date_from > args.date_to:
        parser.error("--date-from must be earlier than or equal to --date-to")

    windows = build_windows(args.date_from, args.date_to, args.windows)

    window_labels = ", ".join(
        f"{h:02d}:{m:02d}–{(datetime(2000,1,1,h,m)+timedelta(minutes=30)).strftime('%H:%M')}"
        for h, m in args.windows
    )

    print(f"\n{'─'*56}")
    print(f"  Source       : {args.src}")
    print(f"  Destination  : {args.dst}")
    print(f"  Date range   : {args.date_from}  →  {args.date_to}")
    print(f"  Windows/day  : {window_labels}")
    print(f"  Total slots  : {len(windows)}")
    print(f"  Recursive    : {args.recursive}")
    print(f"  Output zip   : {args.output}")
    print(f"  Name pattern : <prefix>_YYYY_MM_DD_HHMMSS")
    print(f"{'─'*56}\n")

    # Collect ─────────────────────────────────────────────────────────────────
    print("Scanning source folder…")
    all_files = collect_files(args.src, args.recursive)
    print(f"  {len(all_files)} file(s) found")

    # Filter ──────────────────────────────────────────────────────────────────
    matched, skipped = filter_files(all_files, windows)

    if skipped:
        print(f"  {len(skipped)} file(s) skipped (no timestamp found in name)")
    print(f"  {len(matched)} file(s) match the date/time windows")

    if not matched:
        print("\nNothing to copy. Exiting.")
        return

    # Copy ────────────────────────────────────────────────────────────────────
    print("\nCopying files…")
    copied = copy_files(matched, args.src, args.dst)
    print(f"  {len(copied)} file(s) copied to '{args.dst}'")

    # Compress ────────────────────────────────────────────────────────────────
    print("\nCompressing…")
    compress_to_zip(copied, args.dst, args.output)

    print(f"\nDone! {len(copied)} file(s) saved in '{args.output}'.\n")


if __name__ == "__main__":
    main()
