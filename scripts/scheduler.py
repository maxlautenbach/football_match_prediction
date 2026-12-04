"""
Scheduler Service for Football Match Prediction
Uses APScheduler to automatically schedule prediction jobs after matchday ends.
"""

import datetime
import os
import pickle
import smtplib
import sys
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.date import DateTrigger

# Add BASE_DIR and scripts to path for imports
BASE_DIR = Path(__file__).parent.parent
SCRIPTS_DIR = Path(__file__).parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(SCRIPTS_DIR))

from data_loader import (
    get_current_season,
    refresh_current_season_from_api,
    sync_season_leagues_from_api,
    update_next_matchday_df,
)
from email_digest import build_digest_html, build_digest_subject, build_digest_text

DATA_DIR = BASE_DIR / "data"

# Kicktipp tips are BL1 only — schedule off that league's kickoffs.
TIP_LEAGUE = "bl1"
MATCHDAY_END_BUFFER = datetime.timedelta(hours=3)
DEFAULT_REMINDER_HOURS = 24.0

def _is_scheduler_debug() -> bool:
    """True if SCHEDULER_DEBUG env is set (e.g. for startup job debugging)."""
    return os.getenv("SCHEDULER_DEBUG", "").strip().lower() in ("1", "true", "yes")


def _is_refresh_current_season_from_api() -> bool:
    """True if REFRESH_CURRENT_SEASON_FROM_API env is set (fix stale/corrupt data)."""
    return os.getenv("REFRESH_CURRENT_SEASON_FROM_API", "").strip().lower() in ("1", "true", "yes")


def _debug_schedule(
    next_matchday_df: pd.DataFrame,
    current_matchday: int,
    current_season: int,
    match_df: Optional[pd.DataFrame],
    latest_from_full: Optional[datetime.datetime],
    latest_used: datetime.datetime,
    next_job: datetime.datetime,
) -> None:
    """Print scheduling debug when SCHEDULER_DEBUG=1."""
    if not _is_scheduler_debug():
        return
    wd = ["Mo", "Di", "Mi", "Do", "Fr", "Sa", "So"]
    print("\n" + "=" * 60)
    print("SCHEDULER DEBUG (SCHEDULER_DEBUG=1)")
    print("=" * 60)
    print(f"next_matchday_df: Spieltag {current_matchday}, Saison {current_season}, {len(next_matchday_df)} Spiele")
    dates_nmd = next_matchday_df["date"].tolist()
    for i, d in enumerate(dates_nmd):
        dt = d.to_pydatetime() if hasattr(d, "to_pydatetime") else d
        day = wd[dt.weekday()] if hasattr(dt, "weekday") else ""
        print(f"  [{i+1}] {dt} ({day})")
    nmd_max = next_matchday_df["date"].max()
    if hasattr(nmd_max, "to_pydatetime"):
        nmd_max = nmd_max.to_pydatetime()
    print(f"  -> next_matchday_df['date'].max() = {nmd_max} ({wd[nmd_max.weekday()]})")
    print()
    if match_df is not None:
        subset = match_df[
            (match_df["matchDay"] == current_matchday)
            & (match_df["season"] == current_season)
        ]
        print(f"match_df (full season): {len(match_df)} Spiele, davon Spieltag {current_matchday}: {len(subset)} Spiele")
        for _, row in subset.sort_values("date").iterrows():
            d = row["date"]
            dt = d.to_pydatetime() if hasattr(d, "to_pydatetime") else d
            day = wd[dt.weekday()] if hasattr(dt, "weekday") else ""
            print(f"  {dt} ({day})")
        if latest_from_full is not None:
            print(f"  -> get_latest_match_start_for_matchday() = {latest_from_full} ({wd[latest_from_full.weekday()]})")
        else:
            print("  -> get_latest_match_start_for_matchday() = None (Fallback auf next_matchday_df)")
    else:
        print("match_df: nicht geladen (Datei fehlt?)")
    print()
    print(f"latest_match_start (verwendet): {latest_used} ({wd[latest_used.weekday()]})")
    print(f"next_job = latest + 3h:         {next_job} ({wd[next_job.weekday()]})")
    print("=" * 60 + "\n")


def send_email(
    subject: str,
    body: str,
    receiver: Optional[str] = None,
    smtp_server: Optional[str] = None,
    smtp_port: Optional[int] = None,
    smtp_user: Optional[str] = None,
    smtp_password: Optional[str] = None,
    html_body: Optional[str] = None,
) -> bool:
    """
    Send email with logs / digest.
    
    Args:
        subject: Email subject
        body: Plain-text body
        receiver: Email receiver (from env if not provided)
        smtp_server: SMTP server (default: smtp.gmail.com)
        smtp_port: SMTP port (default: 587)
        smtp_user: SMTP username (optional)
        smtp_password: SMTP password (optional)
        html_body: Optional HTML alternative body
        
    Returns:
        bool: True if email sent successfully
    """
    try:
        import dotenv
        dotenv.load_dotenv()
        
        receiver = receiver or os.getenv("EMAIL_RECEIVER")
        smtp_server = smtp_server or os.getenv("SMTP_SERVER", "smtp.gmail.com")
        smtp_port = smtp_port or int(os.getenv("SMTP_PORT", "587"))
        smtp_user = smtp_user or os.getenv("SMTP_USER")
        smtp_password = smtp_password or os.getenv("SMTP_PASSWORD")
        
        if not receiver:
            print("ERROR: EMAIL_RECEIVER not set, skipping email send")
            return False
        
        # For Gmail and most SMTP servers, authentication is required
        if not smtp_user or not smtp_password:
            print(f"ERROR: SMTP_USER and SMTP_PASSWORD must be set for email sending.")
            print(f"  SMTP_SERVER: {smtp_server}")
            print(f"  SMTP_PORT: {smtp_port}")
            print(f"  SMTP_USER: {'set' if smtp_user else 'NOT SET'}")
            print(f"  SMTP_PASSWORD: {'set' if smtp_password else 'NOT SET'}")
            print(f"  Please set SMTP_USER and SMTP_PASSWORD in .env file")
            return False
        
        if html_body:
            msg: MIMEText | MIMEMultipart = MIMEMultipart("alternative")
            msg["Subject"] = subject
            msg["From"] = smtp_user
            msg["To"] = receiver
            msg.attach(MIMEText(body, "plain", "utf-8"))
            msg.attach(MIMEText(html_body, "html", "utf-8"))
        else:
            msg = MIMEText(body, "plain", "utf-8")
            msg["Subject"] = subject
            msg["From"] = smtp_user
            msg["To"] = receiver
        
        # Send email
        try:
            print(f"Attempting to send email to {receiver} via {smtp_server}:{smtp_port}...")
            with smtplib.SMTP(smtp_server, smtp_port) as server:
                print("  Connecting to SMTP server...")
                server.starttls()
                print("  Starting TLS...")
                print(f"  Logging in as {smtp_user}...")
                server.login(smtp_user, smtp_password)
                print("  Sending message...")
                server.send_message(msg)
            
            print(f"✓ Email sent successfully to {receiver}")
            return True
        except smtplib.SMTPAuthenticationError as e:
            print(f"ERROR: SMTP Authentication failed: {e}")
            print("  Check your SMTP_USER and SMTP_PASSWORD in .env file")
            print("  For Gmail, you need to use an App Password, not your regular password")
            return False
        except smtplib.SMTPException as e:
            print(f"ERROR: SMTP error occurred: {e}")
            import traceback
            traceback.print_exc()
            return False
        except Exception as e:
            print(f"ERROR: Unexpected error sending email: {e}")
            import traceback
            traceback.print_exc()
            return False
    except Exception as e:
        print(f"Error sending email: {e}")
        import traceback
        traceback.print_exc()
        return False


def detect_matchday_end(match_df: pd.DataFrame) -> Optional[datetime.datetime]:
    """
    Detect the start time of the last match in the last completed matchday.
    
    A matchday is considered completed if all matches are either finished or cancelled.
    This handles the edge case where matches are postponed/cancelled.
    
    Args:
        match_df: DataFrame with match data
        
    Returns:
        datetime of the latest match start time of the last completed matchday, or None
    """
    if len(match_df) == 0:
        return None
    
    # Group by matchday and season
    matchday_groups = match_df.groupby(["matchDay", "season"])
    
    completed_matchdays = []
    
    for (matchday, season), group in matchday_groups:
        # Check if all matches in this matchday are finished or cancelled
        # (not future anymore)
        all_completed = ~(group["status"] == "future").any()
        
        if all_completed:
            # Get the latest match start time in this matchday
            latest_match_start = group["date"].max()
            
            # Convert to datetime if needed
            if isinstance(latest_match_start, pd.Timestamp):
                latest_match_start = latest_match_start.to_pydatetime()
            elif not isinstance(latest_match_start, datetime.datetime):
                # If it's a date object, assume evening match at 20:30
                latest_match_start = datetime.datetime.combine(
                    latest_match_start, 
                    datetime.time(20, 30)
                )
            
            completed_matchdays.append({
                "matchday": matchday,
                "season": season,
                "end_date": latest_match_start,
            })
    
    if not completed_matchdays:
        return None
    
    # Get the latest completed matchday
    latest_matchday = max(completed_matchdays, key=lambda x: x["end_date"])
    return latest_matchday["end_date"]


def _to_datetime(value: Any) -> datetime.datetime:
    if isinstance(value, pd.Timestamp):
        return value.to_pydatetime()
    if isinstance(value, datetime.datetime):
        return value
    return datetime.datetime.combine(value, datetime.time(20, 30))


def _league_mask(df: pd.DataFrame, league: str = TIP_LEAGUE) -> pd.Series:
    if len(df) == 0:
        return pd.Series(dtype=bool)
    if "league" not in df.columns:
        return pd.Series(True, index=df.index)
    return df["league"].astype(str).str.lower() == str(league).lower()


def get_latest_match_start_for_matchday(
    match_df: pd.DataFrame,
    matchday: int,
    season: int,
    league: str = TIP_LEAGUE,
) -> Optional[datetime.datetime]:
    """
    Get the latest match start time for a given matchday from the full match dataframe.

    Uses the complete season data so the next run is scheduled after the real matchday end
    (e.g. Sunday evening), even when next_matchday_df only contains a subset of matches.
    Defaults to BL1 (Kicktipp league).
    """
    subset = match_df[
        (match_df["matchDay"] == matchday) & (match_df["season"] == season)
    ]
    subset = subset[_league_mask(subset, league)]
    if len(subset) == 0:
        return None
    return _to_datetime(subset["date"].max())


def matchday_in_progress(
    match_df: pd.DataFrame,
    matchday: int,
    season: int,
    league: str = TIP_LEAGUE,
) -> bool:
    """True if the matchday has both completed and still-future matches (BL1 by default)."""
    subset = match_df[
        (match_df["matchDay"] == matchday) & (match_df["season"] == season)
    ]
    subset = subset[_league_mask(subset, league)]
    if len(subset) == 0:
        return False
    has_future = bool((subset["status"] == "future").any())
    has_done = bool((subset["status"] != "future").any())
    return has_future and has_done


def defer_until_after_in_progress_matchday(
    match_df: pd.DataFrame,
    next_matchday_df: pd.DataFrame,
    current_date: Optional[datetime.datetime] = None,
    league: str = TIP_LEAGUE,
) -> Optional[datetime.datetime]:
    """
    If find_next_match_day points at an in-progress matchday and we are still before
    that matchday's real end (+ buffer), return the defer target. Otherwise None.

    Prevents Saturday partial re-tips / digest mails when the scheduler fired too early.
    """
    if current_date is None:
        current_date = datetime.datetime.now()
    if len(next_matchday_df) == 0:
        return None
    matchday = int(next_matchday_df["matchDay"].iloc[0])
    season = int(next_matchday_df["season"].iloc[0])
    if not matchday_in_progress(match_df, matchday, season, league=league):
        return None
    latest = get_latest_match_start_for_matchday(
        match_df, matchday, season, league=league
    )
    if latest is None:
        latest = _to_datetime(next_matchday_df["date"].max())
    target = latest + MATCHDAY_END_BUFFER
    if current_date < target:
        return target
    return None


def get_next_run_time(
    match_df: pd.DataFrame,
    next_matchday_df: pd.DataFrame,
    current_date: Optional[datetime.datetime] = None,
    league: str = TIP_LEAGUE,
) -> Optional[datetime.datetime]:
    """
    Compute the next job run time from match data only (no file I/O).
    Used for unit tests and mirrors the logic in schedule_next_prediction().
    """
    if current_date is None:
        current_date = datetime.datetime.now()
    if len(next_matchday_df) == 0:
        return None
    current_matchday = next_matchday_df["matchDay"].iloc[0]
    current_season = next_matchday_df["season"].iloc[0]
    latest_match_start = get_latest_match_start_for_matchday(
        match_df, current_matchday, current_season, league=league
    )
    if latest_match_start is None:
        latest_match_start = _to_datetime(next_matchday_df["date"].max())
    tip_mask = _league_mask(match_df, league)
    future_matches = match_df[
        tip_mask
        & (match_df["matchDay"] > current_matchday)
        & (match_df["season"] == current_season)
        & (match_df["status"] == "future")
    ]
    has_next_matchday = len(future_matches) > 0
    if not has_next_matchday or current_matchday >= 34:
        return None
    next_job = latest_match_start + MATCHDAY_END_BUFFER
    if next_job < current_date:
        next_job = current_date + datetime.timedelta(hours=1)
    return next_job


def _load_season_match_df(season: int) -> Optional[pd.DataFrame]:
    pickle_file = DATA_DIR / f"match_df_{int(season)}.pck"
    if not pickle_file.exists():
        return None
    return pd.DataFrame(pickle.load(open(pickle_file, "rb")))


def _first_kickoff(tips_df: Optional[pd.DataFrame]) -> Optional[datetime.datetime]:
    """First BL1 kickoff of the tipped matchday (the deadline for manual tipping)."""
    if tips_df is None or len(tips_df) == 0:
        return None
    season = int(tips_df["Season"].iloc[0])
    matchday = int(tips_df["Matchday"].iloc[0])
    match_df = _load_season_match_df(season)
    if match_df is None:
        return None
    subset = match_df[
        (match_df["matchDay"] == matchday)
        & (match_df["season"] == season)
        & (match_df["status"] == "future")
    ]
    subset = subset[_league_mask(subset)]
    if len(subset) == 0:
        return None
    return _to_datetime(subset["date"].min())


def reminder_time(
    first_kickoff: Optional[datetime.datetime],
    current_date: datetime.datetime,
    hours_before: float,
) -> Optional[datetime.datetime]:
    """
    When to send the "please tip" reminder, or None if no reminder is due
    (disabled, unknown kickoff, or the digest already went out inside the window).
    """
    if first_kickoff is None or hours_before <= 0:
        return None
    when = first_kickoff - datetime.timedelta(hours=hours_before)
    return when if when > current_date else None


def _reminder_hours() -> float:
    raw = os.getenv("REMINDER_HOURS_BEFORE", "").strip()
    try:
        return float(raw) if raw else DEFAULT_REMINDER_HOURS
    except ValueError:
        print(f"WARNING: invalid REMINDER_HOURS_BEFORE={raw!r}, using default")
        return DEFAULT_REMINDER_HOURS


def _tip_url() -> Optional[str]:
    import dotenv

    dotenv.load_dotenv()
    return os.getenv("LINK-TIPPABGABE") or None


def send_reminder(tips_df: pd.DataFrame, first_kickoff: datetime.datetime) -> bool:
    """Mail the tips again shortly before the matchday starts."""
    kwargs: dict[str, Any] = {"tips_df": tips_df}
    manual = {"tip_url": _tip_url(), "first_kickoff": first_kickoff}
    subject = build_digest_subject(**kwargs, reminder=True, first_kickoff=first_kickoff)
    text_body = build_digest_text(**kwargs, **manual)
    html_body = build_digest_html(**kwargs, **manual)
    return send_email(subject, text_body, html_body=html_body)


def _build_and_send_digest(
    *,
    logs: str,
    next_job_datetime: Optional[datetime.datetime],
    tips_df: Optional[pd.DataFrame],
    performance: Optional[dict[str, Any]],
    season_stand: Optional[dict[str, Any]],
    startup: bool = False,
    deferred: bool = False,
    defer_info: Optional[dict[str, Any]] = None,
) -> bool:
    next_job_s = (
        next_job_datetime.strftime("%Y-%m-%d %H:%M:%S") if next_job_datetime else None
    )
    info = dict(defer_info or {})
    if deferred and next_job_s and not info.get("until"):
        info["until"] = next_job_s
    subject = build_digest_subject(
        performance=performance,
        tips_df=tips_df,
        startup=startup,
        deferred=deferred,
        defer_info=info if deferred else None,
        first_kickoff=_first_kickoff(tips_df),
    )
    manual = {"tip_url": _tip_url(), "first_kickoff": _first_kickoff(tips_df)}
    text_body = build_digest_text(
        **manual,
        performance=performance,
        season_stand=season_stand,
        tips_df=tips_df,
        next_job=next_job_s,
        ops_footer=logs,
        deferred=deferred,
        defer_info=info if deferred else None,
    )
    html_body = build_digest_html(
        **manual,
        performance=performance,
        season_stand=season_stand,
        tips_df=tips_df,
        next_job=next_job_s,
        ops_footer=logs,
        deferred=deferred,
        defer_info=info if deferred else None,
    )
    return send_email(subject, text_body, html_body=html_body)


def run_prediction_job() -> dict[str, Any]:
    """
    Run prediction, archive tips, and score previous matchday.

    Tips are not submitted automatically: the digest mail asks to enter them by hand.

    If the next tip target is an in-progress matchday and we are still before that
    matchday's real end (+3h), skip tips/mail and only reschedule.

    Returns:
        dict with logs, next_job_datetime, tips_df, performance, season_stand, deferred
    """
    import io
    from contextlib import redirect_stdout, redirect_stderr

    from eval.matchday_report import find_previous_scorable_matchday, season_standing
    from predict import generate_predictions

    logs: list[str] = []
    logs.append("=" * 60)
    logs.append("Football Prediction Job")
    logs.append("=" * 60)
    logs.append(f"Started at: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logs.append("")

    results_df: Optional[pd.DataFrame] = None
    performance: Optional[dict[str, Any]] = None
    season_stand: Optional[dict[str, Any]] = None
    deferred = False

    if _is_refresh_current_season_from_api():
        logs.append("REFRESH_CURRENT_SEASON_FROM_API=1: Refreshing current season from API...")
        refresh_current_season_from_api(data_dir=DATA_DIR, verbose=True)
        logs.append("")
    else:
        # Keep BL1 fixtures current (Sunday kickoffs) without wiping other leagues.
        try:
            logs.append("Syncing BL1 fixtures from API before tip/schedule decision...")
            sync_season_leagues_from_api(
                data_dir=DATA_DIR, leagues=[TIP_LEAGUE], verbose=True
            )
            logs.append("")
        except Exception as e:
            logs.append(f"WARNING: BL1 fixture sync failed: {e}")
            logs.append("")

    # Early-fire guard: in-progress matchday → reschedule to real end, no tips.
    defer_info: Optional[dict[str, Any]] = None
    try:
        now = datetime.datetime.now()
        season = get_current_season(now)
        match_df = _load_season_match_df(season)
        update_next_matchday_df(data_dir=DATA_DIR, current_date=now, verbose=True)
        next_path = DATA_DIR / "next_matchday_df.pck"
        if match_df is not None and next_path.exists():
            next_matchday_df = pd.DataFrame(pickle.load(open(next_path, "rb")))
            defer_to = defer_until_after_in_progress_matchday(
                match_df, next_matchday_df, current_date=now
            )
            if defer_to is not None:
                deferred = True
                md = int(next_matchday_df["matchDay"].iloc[0])
                remaining = int(len(next_matchday_df))
                until_s = defer_to.strftime("%Y-%m-%d %H:%M:%S")
                defer_info = {
                    "matchday": md,
                    "remaining_matches": remaining,
                    "until": until_s,
                }
                msg = (
                    f"DEFER: Spieltag {md} still in progress "
                    f"({remaining} future matches left). "
                    f"Skipping tips until {until_s}"
                )
                logs.append(msg)
                print(msg)
                logs.append("")
                logs.append("=" * 60)
                logs.append(
                    f"Job deferred at: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
                )
                logs.append("=" * 60)
                return {
                    "logs": "\n".join(logs),
                    "next_job_datetime": defer_to,
                    "tips_df": None,
                    "performance": None,
                    "season_stand": None,
                    "deferred": True,
                    "defer_info": defer_info,
                }
    except Exception as e:
        logs.append(f"WARNING: early-fire defer check failed: {e}")
        logs.append("")

    logs.append("Running predictions (archive tips)...")
    logs.append("-" * 60)
    try:
        stdout_capture = io.StringIO()
        stderr_capture = io.StringIO()

        with redirect_stdout(stdout_capture), redirect_stderr(stderr_capture):
            results_df = generate_predictions(save_csv=False, verbose=True, archive_tips=True)

        stdout_output = stdout_capture.getvalue()
        stderr_output = stderr_capture.getvalue()

        logs.append(stdout_output)
        if stderr_output:
            logs.append("STDERR:")
            logs.append(stderr_output)

        print(stdout_output)
        if stderr_output:
            print("STDERR:", stderr_output)

    except Exception as e:
        error_msg = f"ERROR running predictions: {e}"
        logs.append(error_msg)
        print(error_msg)
        import traceback

        tb = traceback.format_exc()
        logs.append(tb)
        print(tb)

    if results_df is not None and len(results_df) > 0:
        tip_season = int(results_df["Season"].iloc[0])
        tip_matchday = int(results_df["Matchday"].iloc[0])
        match_df = _load_season_match_df(tip_season)
        if match_df is not None:
            try:
                performance = find_previous_scorable_matchday(
                    tip_season, tip_matchday, match_df
                )
                if performance is not None:
                    logs.append("")
                    logs.append(
                        f"Previous matchday {performance['matchday']}: "
                        f"{performance['points']} pts "
                        f"(E={performance.get('expected')}, "
                        f"z={performance.get('z_score')})"
                    )
                up_to = (
                    int(performance["matchday"])
                    if performance is not None
                    else tip_matchday - 1
                )
                if up_to >= 1:
                    season_stand = season_standing(
                        tip_season, match_df, up_to_matchday=up_to
                    )
            except Exception as e:
                logs.append(f"WARNING: matchday scoring failed: {e}")
                print(f"WARNING: matchday scoring failed: {e}")

    logs.append("")
    logs.append("=" * 60)
    logs.append(f"Job completed at: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logs.append("=" * 60)

    next_job_datetime = schedule_next_prediction()
    return {
        "logs": "\n".join(logs),
        "next_job_datetime": next_job_datetime,
        "tips_df": results_df,
        "performance": performance,
        "season_stand": season_stand,
        "deferred": deferred,
        "defer_info": defer_info,
    }


def schedule_next_prediction() -> Optional[datetime.datetime]:
    """
    Schedule the next prediction job based on the matchday we just predicted for.
    
    Uses the full season match_df (BL1) to get the latest match start time of the
    tipped matchday, so the job is scheduled for after the real matchday end
    (e.g. Sunday evening + 3h).
    
    Returns:
        datetime of next scheduled job, or None if not scheduled
    """
    # Optional override for testing: SCHEDULER_TEST_NOW=2025-03-09T22:00:00
    test_now = os.getenv("SCHEDULER_TEST_NOW")
    if test_now:
        try:
            current_date = datetime.datetime.strptime(
                test_now, "%Y-%m-%dT%H:%M:%S"
            )
        except ValueError:
            current_date = datetime.datetime.now()
    else:
        current_date = datetime.datetime.now()
    
    try:
        # Ensure Sunday fixtures etc. are present before computing end time.
        try:
            sync_season_leagues_from_api(
                data_dir=DATA_DIR,
                current_date=current_date,
                leagues=[TIP_LEAGUE],
                verbose=_is_scheduler_debug(),
            )
        except Exception as e:
            print(f"WARNING: BL1 sync before schedule failed: {e}")

        # Load next_matchday_df to get the matchday we just predicted for
        next_matchday_path = DATA_DIR / "next_matchday_df.pck"
        
        if not next_matchday_path.exists():
            print(f"next_matchday_df.pck not found, trying to use matchday end detection")
            # Fallback: use matchday end detection
            current_season = get_current_season(current_date)
            pickle_file = DATA_DIR / f"match_df_{current_season}.pck"
            
            if not pickle_file.exists():
                print(f"No pickle file found for season {current_season}")
                return None
            
            match_df = pd.DataFrame(pickle.load(open(pickle_file, "rb")))
            matchday_end_date = detect_matchday_end(match_df)
            
            if matchday_end_date is None:
                print("No completed matchday found")
                return None
            
            # Schedule for matchday_end + 3 hours
            if isinstance(matchday_end_date, datetime.datetime):
                next_job_datetime = matchday_end_date + MATCHDAY_END_BUFFER
            else:
                # If it's just a date, assume evening match (20:30) + 3 hours
                next_job_datetime = datetime.datetime.combine(
                    matchday_end_date, 
                    datetime.time(23, 30)
                )
        else:
            next_matchday_df = pd.DataFrame(pickle.load(open(next_matchday_path, "rb")))
            
            if len(next_matchday_df) == 0:
                print("next_matchday_df is empty")
                return None
            
            current_matchday = next_matchday_df["matchDay"].iloc[0]
            current_season = next_matchday_df["season"].iloc[0]
            
            # Use full season match_df for latest match start so we schedule after
            # the real matchday end (e.g. Sunday), not just what's in next_matchday_df
            pickle_file = DATA_DIR / f"match_df_{current_season}.pck"
            match_df = None
            if pickle_file.exists():
                match_df = pd.DataFrame(pickle.load(open(pickle_file, "rb")))
            
            latest_from_full = None
            latest_match_start = None
            if match_df is not None:
                latest_from_full = get_latest_match_start_for_matchday(
                    match_df, current_matchday, current_season, league=TIP_LEAGUE
                )
                latest_match_start = latest_from_full
            if latest_match_start is None:
                latest_match_start = _to_datetime(next_matchday_df["date"].max())
            
            # Check if there is a next matchday (Edge Case: Spieltag 34 is the last)
            has_next_matchday = False
            if match_df is not None:
                tip_mask = _league_mask(match_df, TIP_LEAGUE)
                future_matches = match_df[
                    tip_mask
                    & (match_df["matchDay"] > current_matchday)
                    & (match_df["season"] == current_season)
                    & (match_df["status"] == "future")
                ]
                has_next_matchday = len(future_matches) > 0
            
            if not has_next_matchday or current_matchday >= 34:
                # Last matchday of season - no next job to schedule
                print(f"Spieltag {current_matchday} is the last matchday of the season. No further job will be scheduled.")
                return None
            
            # Schedule for latest match start + 3 hours
            next_job_datetime = latest_match_start + MATCHDAY_END_BUFFER
            
            if _is_scheduler_debug():
                _debug_schedule(
                    next_matchday_df=next_matchday_df,
                    current_matchday=int(current_matchday),
                    current_season=int(current_season),
                    match_df=match_df,
                    latest_from_full=latest_from_full,
                    latest_used=latest_match_start,
                    next_job=next_job_datetime,
                )
            
            print(f"Current matchday: {current_matchday}, latest match starts: {latest_match_start.strftime('%Y-%m-%d %H:%M')}, scheduling job for: {next_job_datetime.strftime('%Y-%m-%d %H:%M:%S')}")
        
        # If the calculated time is in the past, schedule for 1 hour from now
        if next_job_datetime < current_date:
            next_job_datetime = current_date + datetime.timedelta(hours=1)
            print(f"Calculated time was in the past, scheduling for 1 hour from now: {next_job_datetime.strftime('%Y-%m-%d %H:%M:%S')}")
        
        return next_job_datetime
    except Exception as e:
        print(f"Error scheduling next prediction: {e}")
        import traceback
        traceback.print_exc()
        return None


def _skip_startup_job() -> bool:
    """True if SCHEDULER_SKIP_STARTUP_JOB is set (schedule only, no tip on boot)."""
    return os.getenv("SCHEDULER_SKIP_STARTUP_JOB", "").strip().lower() in ("1", "true", "yes")


class PredictionScheduler:
    """Scheduler for prediction jobs."""
    
    def __init__(self):
        self.scheduler = BlockingScheduler()
        self.next_job_id = None
    
    def job_wrapper(self):
        """Wrapper for scheduled job that sends digest email after execution."""
        print(f"\n{'='*60}")
        print(f"Scheduled job started at {datetime.datetime.now()}")
        print(f"{'='*60}\n")

        tips_df = None
        performance = None
        season_stand = None
        deferred = False
        try:
            result = run_prediction_job()
            logs = result["logs"]
            next_job_datetime = result["next_job_datetime"]
            tips_df = result.get("tips_df")
            performance = result.get("performance")
            season_stand = result.get("season_stand")
            deferred = bool(result.get("deferred"))
        except Exception as e:
            logs = f"FATAL in prediction job: {e}\n"
            import traceback

            logs += traceback.format_exc()
            print(logs)
            next_job_datetime = schedule_next_prediction()

        if next_job_datetime:
            logs += f"\n\nNächster geplanter Job: {next_job_datetime.strftime('%Y-%m-%d %H:%M:%S')}"
            self.schedule_job(next_job_datetime)
        else:
            logs += "\n\n⚠️ KEIN WEITERER JOB EINGEPLANT"
            logs += "\nDies war vermutlich der letzte Spieltag der Saison (Spieltag 34)."
            logs += "\nDie Saison ist beendet. Keine weiteren Predictions werden automatisch geplant."

        if deferred:
            print("Deferred early run — no digest email.")
            return

        email_sent = _build_and_send_digest(
            logs=logs,
            next_job_datetime=next_job_datetime,
            tips_df=tips_df,
            performance=performance,
            season_stand=season_stand,
            startup=False,
        )
        if not email_sent:
            print("WARNING: Email could not be sent. Check SMTP configuration.")
        self.schedule_reminder(tips_df)

    def schedule_reminder(self, tips_df: Optional[pd.DataFrame]):
        """Schedule the "please tip" reminder before the first kickoff."""
        kickoff = _first_kickoff(tips_df)
        when = reminder_time(kickoff, datetime.datetime.now(), _reminder_hours())
        if when is None:
            return
        self.scheduler.add_job(
            send_reminder,
            trigger=DateTrigger(run_date=when),
            args=[tips_df, kickoff],
            id="tip_reminder",
            replace_existing=True,
            misfire_grace_time=3600,
        )
        print(f"Scheduled tip reminder for: {when.strftime('%Y-%m-%d %H:%M:%S')}")

    def schedule_job(self, job_datetime: datetime.datetime):
        """
        Schedule a prediction job at the specified datetime.
        
        Args:
            job_datetime: When to run the job
        """
        # Remove existing job if any
        if self.next_job_id:
            try:
                self.scheduler.remove_job(self.next_job_id)
            except Exception:
                pass
        
        # Schedule new job
        job_id = f"prediction_job_{job_datetime.strftime('%Y%m%d_%H%M%S')}"
        self.scheduler.add_job(
            self.job_wrapper,
            trigger=DateTrigger(run_date=job_datetime),
            id=job_id,
        )
        self.next_job_id = job_id
        
        print(f"Scheduled prediction job for: {job_datetime.strftime('%Y-%m-%d %H:%M:%S')}")
    
    def run_startup_test_job(self):
        """Run the tip job once on startup, then schedule the next matchday job."""
        os.environ["SCHEDULER_DEBUG"] = "1"
        print(f"\n{'='*60}")
        print("Running startup job... (SCHEDULER_DEBUG=1 for scheduling details)")
        print(f"{'='*60}\n")

        tips_df = None
        performance = None
        season_stand = None
        deferred = False
        defer_info = None
        try:
            result = run_prediction_job()
            logs = result["logs"]
            next_job_datetime = result["next_job_datetime"]
            tips_df = result.get("tips_df")
            performance = result.get("performance")
            season_stand = result.get("season_stand")
            deferred = bool(result.get("deferred"))
            defer_info = result.get("defer_info")
        except Exception as e:
            logs = f"FATAL in startup prediction job: {e}\n"
            import traceback

            logs += traceback.format_exc()
            print(logs)
            next_job_datetime = schedule_next_prediction()

        if next_job_datetime:
            logs += f"\n\nNächster geplanter Job: {next_job_datetime.strftime('%Y-%m-%d %H:%M:%S')}"
            self.schedule_job(next_job_datetime)
        else:
            logs += "\n\n⚠️ KEIN WEITERER JOB EINGEPLANT"
            logs += "\nDies war vermutlich der letzte Spieltag der Saison (Spieltag 34)."
            logs += "\nDie Saison ist beendet. Keine weiteren Predictions werden automatisch geplant."

        email_sent = _build_and_send_digest(
            logs=logs,
            next_job_datetime=next_job_datetime,
            tips_df=tips_df,
            performance=performance,
            season_stand=season_stand,
            startup=True,
            deferred=deferred,
            defer_info=defer_info,
        )
        if not email_sent:
            print("WARNING: Email could not be sent. Check SMTP configuration.")

        self.schedule_reminder(tips_df)

        print("\nStartup job completed!" + (" (deferred)" if deferred else ""))

    def schedule_only_on_startup(self):
        """Schedule the next job without tipping (useful on redeploy)."""
        os.environ.setdefault("SCHEDULER_DEBUG", "1")
        print(f"\n{'='*60}")
        print("SCHEDULER_SKIP_STARTUP_JOB=1 — scheduling next job only (no tip on boot)")
        print(f"{'='*60}\n")
        next_job_datetime = schedule_next_prediction()
        if next_job_datetime:
            self.schedule_job(next_job_datetime)
        else:
            print("No next job could be scheduled (check data/next_matchday_df.pck).")
    
    def start(self):
        """Start the scheduler."""
        print("Starting scheduler...")
        print(f"Current time: {datetime.datetime.now()}")
        print(f"DATA_DIR={DATA_DIR}")
        print(f"Artifacts ready check: {(BASE_DIR / 'artifacts' / 'bundle.json').exists()}")

        # Ensure next_matchday exists before scheduling
        try:
            from data_loader import update_match_data_delta, update_next_matchday_df

            update_match_data_delta(data_dir=DATA_DIR, verbose=True)
            update_next_matchday_df(data_dir=DATA_DIR, verbose=True)
        except Exception as e:
            print(f"WARNING: delta/next_matchday refresh failed: {e}")
        
        if _skip_startup_job():
            self.schedule_only_on_startup()
        else:
            self.run_startup_test_job()
        
        # Start scheduler (will run continuously)
        print("\nScheduler running. Waiting for scheduled jobs...")
        try:
            self.scheduler.start()
        except KeyboardInterrupt:
            print("\nScheduler stopped by user")
        except Exception as e:
            print(f"Error in scheduler: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    scheduler = PredictionScheduler()
    scheduler.start()

