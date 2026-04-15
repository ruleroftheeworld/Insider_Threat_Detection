"""
preprocess.py
=============
CERT Insider Threat Dataset (r4.2) — Data Preprocessing Module
Handles: logon, file, device, email logs
Outputs: processed.csv + visualization plots
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
import warnings

warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR = "data"           # folder containing CERT CSVs
OUTPUT_DIR = "outputs"
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")
AFTER_HOURS_START = 18      # 6 PM
AFTER_HOURS_END = 8         # 8 AM

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

sns.set_theme(style="darkgrid", palette="muted")
PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]


# ── 1. Loaders ────────────────────────────────────────────────────────────────

def _load_csv(filename: str, required_cols: list[str]) -> pd.DataFrame:
    """Load a CERT CSV, return empty DataFrame if missing."""
    path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(path):
        print(f"[WARN] {filename} not found  skipping. - preprocess.py:40")
        return pd.DataFrame(columns=required_cols)
    df = pd.read_csv(path, low_memory=False)
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"{filename} missing columns: {missing}")
    return df


def load_logon(path: str = None) -> pd.DataFrame:
    df = _load_csv(path or "logon.csv", ["user", "date", "activity"])
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["hour"] = df["date"].dt.hour
    return df


def load_file(path: str = None) -> pd.DataFrame:
    df = _load_csv(path or "file.csv", ["user", "date"])
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["hour"] = df["date"].dt.hour
    return df


def load_device(path: str = None) -> pd.DataFrame:
    df = _load_csv(path or "device.csv", ["user", "date"])
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


def load_email(path: str = None) -> pd.DataFrame:
    df = _load_csv(path or "email.csv", ["user", "date"])
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["hour"] = df["date"].dt.hour
    return df


# ── 2. Feature Engineering ────────────────────────────────────────────────────

def _is_after_hours(hour_series: pd.Series) -> pd.Series:
    return (hour_series >= AFTER_HOURS_START) | (hour_series < AFTER_HOURS_END)


def build_features(logon: pd.DataFrame,
                   file: pd.DataFrame,
                   device: pd.DataFrame,
                   email: pd.DataFrame) -> pd.DataFrame:
    """Aggregate all logs into one feature row per user."""

    users = set()
    for df in [logon, file, device, email]:
        if not df.empty:
            users.update(df["user"].dropna().unique())
    users = sorted(users)
    feat = pd.DataFrame({"user": users}).set_index("user")

    # ── Login frequency ──────────────────────────────────────────────────────
    if not logon.empty:
        feat["login_count"] = (
            logon.groupby("user").size().reindex(feat.index, fill_value=0)
        )
        # after-hours logons
        ah_logon = logon[_is_after_hours(logon["hour"])]
        feat["after_hours_logon"] = (
            ah_logon.groupby("user").size().reindex(feat.index, fill_value=0)
        )
        # logon/logoff ratio (anomaly: many logons, few logoffs)
        if "activity" in logon.columns:
            logon_ev = logon[logon["activity"].str.lower() == "logon"]
            logoff_ev = logon[logon["activity"].str.lower() == "logoff"]
            lc = logon_ev.groupby("user").size().reindex(feat.index, fill_value=0)
            lf = logoff_ev.groupby("user").size().reindex(feat.index, fill_value=1)
            feat["logon_logoff_ratio"] = (lc / lf.replace(0, 1)).round(4)
        else:
            feat["logon_logoff_ratio"] = 0.0
    else:
        feat["login_count"] = 0
        feat["after_hours_logon"] = 0
        feat["logon_logoff_ratio"] = 0.0

    # ── File access ──────────────────────────────────────────────────────────
    if not file.empty:
        feat["file_access_count"] = (
            file.groupby("user").size().reindex(feat.index, fill_value=0)
        )
        if "hour" in file.columns:
            ah_file = file[_is_after_hours(file["hour"])]
            feat["after_hours_file"] = (
                ah_file.groupby("user").size().reindex(feat.index, fill_value=0)
            )
        else:
            feat["after_hours_file"] = 0
    else:
        feat["file_access_count"] = 0
        feat["after_hours_file"] = 0

    # ── Device usage ─────────────────────────────────────────────────────────
    if not device.empty:
        feat["device_events"] = (
            device.groupby("user").size().reindex(feat.index, fill_value=0)
        )
        # unique devices per user
        if "pc" in device.columns:
            feat["unique_devices"] = (
                device.groupby("user")["pc"].nunique().reindex(feat.index, fill_value=0)
            )
        else:
            feat["unique_devices"] = 0
    else:
        feat["device_events"] = 0
        feat["unique_devices"] = 0

    # ── Email activity ───────────────────────────────────────────────────────
    if not email.empty:
        feat["email_count"] = (
            email.groupby("user").size().reindex(feat.index, fill_value=0)
        )
        if "to" in email.columns:
            # emails sent to external (non-company) addresses
            ext_mask = email["to"].astype(str).str.contains(r"@(?!dtaa\.com)", na=False)
            feat["external_emails"] = (
                email[ext_mask].groupby("user").size().reindex(feat.index, fill_value=0)
            )
        else:
            feat["external_emails"] = 0
        if "hour" in email.columns:
            ah_email = email[_is_after_hours(email["hour"])]
            feat["after_hours_email"] = (
                ah_email.groupby("user").size().reindex(feat.index, fill_value=0)
            )
        else:
            feat["after_hours_email"] = 0
    else:
        feat["email_count"] = 0
        feat["external_emails"] = 0
        feat["after_hours_email"] = 0

    # ── Composite after-hours score ──────────────────────────────────────────
    feat["after_hours_total"] = (
        feat["after_hours_logon"]
        + feat["after_hours_file"]
        + feat["after_hours_email"]
    )

    feat = feat.reset_index()
    print(f"[OK] Feature matrix: {feat.shape[0]} users × {feat.shape[1]} features - preprocess.py:192")
    return feat


# ── 3. Normalization ──────────────────────────────────────────────────────────

def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Min-max normalize all numeric feature columns (except 'user')."""
    feat_cols = [c for c in df.columns if c != "user"]
    scaler = MinMaxScaler()
    df_norm = df.copy()
    df_norm[feat_cols] = scaler.fit_transform(df[feat_cols].astype(float))
    print(f"[OK] Normalized {len(feat_cols)} feature columns. - preprocess.py:204")
    return df_norm


# ── 4. Visualizations ─────────────────────────────────────────────────────────

def plot_activity_distribution(df: pd.DataFrame):
    """Bar charts of mean activity levels across users."""
    cols = [
        "login_count", "file_access_count", "device_events",
        "email_count", "after_hours_total"
    ]
    cols = [c for c in cols if c in df.columns]
    means = df[cols].mean().sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(means.index, means.values, color=PALETTE[:len(means)], edgecolor="white", linewidth=0.6)
    ax.set_title("Mean Activity Levels per User (normalized)", fontsize=14, pad=12)
    ax.set_ylabel("Mean Value")
    ax.set_xlabel("Feature")
    ax.set_xticklabels(means.index, rotation=25, ha="right")
    for bar, val in zip(bars, means.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "activity_distribution.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[PLOT] Saved → {path} - preprocess.py:232")


def plot_time_patterns(logon: pd.DataFrame, email: pd.DataFrame, file: pd.DataFrame):
    """Hourly event volume across log types."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=False)
    datasets = [
        (logon, "Logon events", PALETTE[0]),
        (email, "Email events", PALETTE[1]),
        (file,  "File events",  PALETTE[2]),
    ]
    for ax, (df, title, color) in zip(axes, datasets):
        if not df.empty and "hour" in df.columns:
            counts = df["hour"].value_counts().sort_index()
            ax.bar(counts.index, counts.values, color=color, edgecolor="white", linewidth=0.4)
            ax.axvspan(0, AFTER_HOURS_END, alpha=0.08, color="red", label="After hours")
            ax.axvspan(AFTER_HOURS_START, 24, alpha=0.08, color="red")
            ax.set_title(title, fontsize=12)
            ax.set_xlabel("Hour of day")
            ax.set_ylabel("Event count")
            ax.set_xticks(range(0, 24, 3))
        else:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title, fontsize=12)
    fig.suptitle("Hourly Activity Patterns  (red shading = after hours)", fontsize=13, y=1.02)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "time_patterns.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] Saved → {path} - preprocess.py:261")


def plot_feature_heatmap(df: pd.DataFrame, top_n: int = 40):
    """Heatmap of feature values for the top-N most active users."""
    feat_cols = [c for c in df.columns if c != "user"]
    activity_score = df[feat_cols].sum(axis=1)
    top_users = df.loc[activity_score.nlargest(top_n).index].set_index("user")

    fig, ax = plt.subplots(figsize=(12, max(6, top_n * 0.22)))
    sns.heatmap(
        top_users[feat_cols],
        ax=ax,
        cmap="YlOrRd",
        linewidths=0.3,
        linecolor="white",
        cbar_kws={"label": "Normalized value"},
    )
    ax.set_title(f"Feature Heatmap — Top {top_n} Most Active Users", fontsize=13, pad=12)
    ax.set_xlabel("Feature")
    ax.set_ylabel("User")
    ax.tick_params(axis="x", rotation=30)
    ax.tick_params(axis="y", labelsize=7)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "feature_heatmap.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[PLOT] Saved → {path} - preprocess.py:288")


def plot_after_hours_vs_logins(df: pd.DataFrame):
    """Scatter: login_count vs after_hours_total — quick anomaly eye-test."""
    if "login_count" not in df.columns or "after_hours_total" not in df.columns:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(
        df["login_count"], df["after_hours_total"],
        alpha=0.55, s=18, color=PALETTE[3], edgecolors="white", linewidth=0.3
    )
    ax.set_title("Login Count vs After-Hours Activity (normalized)", fontsize=13)
    ax.set_xlabel("Login count (normalized)")
    ax.set_ylabel("After-hours total (normalized)")
    # highlight top-right quadrant (high login + high after-hours)
    ax.axvline(0.7, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.axhline(0.7, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.text(0.72, 0.92, "High risk zone", fontsize=8, color="gray", transform=ax.transAxes)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "after_hours_vs_logins.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[PLOT] Saved → {path} - preprocess.py:311")


# ── 5. Synthetic data generator (for testing without real CERT files) ─────────

def generate_synthetic_cert(n_users: int = 200, seed: int = 42) -> dict[str, pd.DataFrame]:
    """
    Generate minimal synthetic CERT-like DataFrames for pipeline testing.
    Returns dict with keys: logon, file, device, email
    """
    rng = np.random.default_rng(seed)
    users = [f"USER{i:04d}" for i in range(1, n_users + 1)]
    base_date = pd.Timestamp("2010-01-01")

    def rand_dates(n):
        offsets = rng.integers(0, 365 * 24 * 3600, size=n)
        return [base_date + pd.Timedelta(seconds=int(o)) for o in offsets]

    # ── logon ────────────────────────────────────────────────────────────────
    n_log = n_users * 30
    logon_users = rng.choice(users, n_log)
    logon_activities = rng.choice(["Logon", "Logoff"], n_log, p=[0.5, 0.5])
    logon = pd.DataFrame({
        "user": logon_users,
        "date": rand_dates(n_log),
        "activity": logon_activities,
        "pc": rng.choice([f"PC{i:03d}" for i in range(1, 51)], n_log),
    })

    # ── file ─────────────────────────────────────────────────────────────────
    n_file = n_users * 20
    file = pd.DataFrame({
        "user": rng.choice(users, n_file),
        "date": rand_dates(n_file),
        "filename": rng.choice([f"file_{i}.txt" for i in range(100)], n_file),
    })

    # ── device ───────────────────────────────────────────────────────────────
    n_dev = n_users * 5
    device = pd.DataFrame({
        "user": rng.choice(users, n_dev),
        "date": rand_dates(n_dev),
        "pc": rng.choice([f"PC{i:03d}" for i in range(1, 51)], n_dev),
        "activity": rng.choice(["Connect", "Disconnect"], n_dev),
    })

    # ── email ─────────────────────────────────────────────────────────────────
    n_email = n_users * 15
    domains = ["dtaa.com"] * 8 + ["gmail.com", "yahoo.com"]
    email = pd.DataFrame({
        "user": rng.choice(users, n_email),
        "date": rand_dates(n_email),
        "to": [f"user@{rng.choice(domains)}" for _ in range(n_email)],
        "size": rng.integers(1000, 5_000_000, n_email),
    })

    # inject a few "threat" users with extreme after-hours activity
    for threat_user in rng.choice(users, 5, replace=False):
        extra_dates = [base_date + pd.Timedelta(hours=int(h)) for h in
                       rng.integers(18 * 30, 18 * 30 + 500, 80)]
        extra = pd.DataFrame({
            "user": [threat_user] * 80,
            "date": extra_dates,
            "activity": ["Logon"] * 80,
            "pc": ["PC999"] * 80,
        })
        logon = pd.concat([logon, extra], ignore_index=True)

    print(f"[SYNTH] Generated {n_users} users across 4 log types. - preprocess.py:379")
    return {"logon": logon, "file": file, "device": device, "email": email}


# ── 6. Main pipeline ──────────────────────────────────────────────────────────

def run(use_synthetic: bool = False):
    print("\n===   CERT Insider Threat Preprocessing ===\n - preprocess.py:386")

    if use_synthetic:
        print("[MODE] Using synthetic data (no real CERT files needed) - preprocess.py:389")
        syn = generate_synthetic_cert()
        logon  = syn["logon"]
        file   = syn["file"]
        device = syn["device"]
        email  = syn["email"]
        # parse dates
        for df in [logon, file, device, email]:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            if "date" in df.columns:
                df["hour"] = df["date"].dt.hour
    else:
        print("[MODE] Loading real CERT CSV files from ./data/ - preprocess.py:401")
        logon  = load_logon()
        file   = load_file()
        device = load_device()
        email  = load_email()

    print("\n[STEP 1] Building feature matrix... - preprocess.py:407")
    features = build_features(logon, file, device, email)

    print("\n[STEP 2] Normalizing features... - preprocess.py:410")
    features_norm = normalize(features)

    out_path = os.path.join(OUTPUT_DIR, "processed.csv")
    features_norm.to_csv(out_path, index=False)
    print(f"\n  [SAVED] processed.csv → {out_path} - preprocess.py:415")
    print(f"Shape: {features_norm.shape} - preprocess.py:416")

    print("\n[STEP 3] Generating visualizations... - preprocess.py:418")
    plot_activity_distribution(features_norm)
    plot_time_patterns(logon, email, file)
    plot_feature_heatmap(features_norm)
    plot_after_hours_vs_logins(features_norm)

    print("\n=== Preprocessing complete === - preprocess.py:424")
    print(f"Outputs → {OUTPUT_DIR}/ - preprocess.py:425")
    print(f"Plots   → {PLOTS_DIR}/\n - preprocess.py:426")

    return features_norm


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="CERT Insider Threat — Preprocessing")
    parser.add_argument("--synthetic", action="store_true",
                        help="Use synthetic data instead of real CERT CSVs")
    args = parser.parse_args()
    run(use_synthetic=args.synthetic)