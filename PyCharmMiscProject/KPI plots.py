import matplotlib
matplotlib.use("Agg")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================================
# LOAD CSV
# ==========================================================

csv_file = r"C:\New folder (2)\CSV\All_Clusters_1p5_to_2p1.csv"

df = pd.read_csv(csv_file)

# ==========================================================
# OUTPUT FOLDER
# ==========================================================

plot_folder = Path(
    r"C:\New folder (2)\CSV"
)

plot_folder.mkdir(exist_ok=True)

# ==========================================================
# CLEAN DATA
# ==========================================================

df = df.dropna(
    subset=[
        "AzDeg",
        "RangeRad",
        "VrelRad",
        "Rcs"
    ]
)

df = df[df["Rcs"] > -100]

# ==========================================================
# AZIMUTH BINNING
# ==========================================================

df["AngleCenter"] = (
    np.round(df["AzDeg"] / 2) * 2
)

# ==========================================================
# DETECTION RATE
# ==========================================================

detection_rate = (
    df.groupby("AngleCenter")
      .size()
)

detection_rate = (
    detection_rate /
    detection_rate.max()
) * 100

# ==========================================================
# RCS STATS
# ==========================================================

rcs_stats = (
    df.groupby("AngleCenter")["Rcs"]
      .agg(["mean", "min", "max"])
      .reset_index()
)

# ==========================================================
# RANGE STATS
# ==========================================================

range_stats = (
    df.groupby("AngleCenter")["RangeRad"]
      .agg(["mean", "min", "max"])
      .reset_index()
)

# ==========================================================
# VELOCITY STATS
# ==========================================================

vel_stats = (
    df.groupby("AngleCenter")["VrelRad"]
      .agg(["mean", "min", "max"])
      .reset_index()
)

# ==========================================================
# AZIMUTH PERFORMANCE
# ==========================================================

azi_stats = (
    df.groupby("AngleCenter")["AzDeg"]
      .agg(["mean", "std"])
      .reset_index()
)
# ==========================================================
# CHECK ELEVATION COLUMN
# ==========================================================

elevation_col = None

possible_elevation_cols = [
    "ElDeg",
    "Elevation",
    "ElevDeg",
    "ElevationAngle",
    "ElAngle"
]

for col in possible_elevation_cols:
    if col in df.columns:
        elevation_col = col
        break

print("Elevation Column Found:", elevation_col)

# ==========================================================
# ELEVATION PERFORMANCE
# ==========================================================

elevation_col = None

if "ElevAng" in df.columns:
    elevation_col = "ElevAng"

    elev_stats = (
        df.groupby("AngleCenter")[elevation_col]
          .agg(["mean", "std"])
          .reset_index()
    )

print("Elevation Column Found:", elevation_col)


# ==========================================================
# 1. DETECTION RATE
# ==========================================================

plt.figure(figsize=(12,6))

plt.plot(
    detection_rate.index,
    detection_rate.values,
    marker='o',
    linewidth=2
)

plt.title("Detection Rate vs Azimuth Angle")
plt.xlabel("Azimuth Angle (deg)")
plt.ylabel("Detection Rate (%)")

plt.grid(True)

plt.savefig(
    plot_folder /
    "01_DetectionRate_vs_Angle.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==========================================================
# 2. RCS VS ANGLE
# ==========================================================

rcs_lower = (
    rcs_stats["mean"] -
    rcs_stats["min"]
)

rcs_upper = (
    rcs_stats["max"] -
    rcs_stats["mean"]
)

plt.figure(figsize=(14,7))

plt.errorbar(
    rcs_stats["AngleCenter"],
    rcs_stats["mean"],
    yerr=[rcs_lower, rcs_upper],
    fmt='o-',
    capsize=5,
    linewidth=2
)

plt.title("RCS vs Azimuth Angle")

plt.xlabel("Azimuth Angle (deg)")
plt.ylabel("Measured RCS")

plt.grid(True)

plt.savefig(
    plot_folder /
    "02_RCS_vs_Angle.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==========================================================
# 3. RANGE VS ANGLE
# ==========================================================

range_lower = (
    range_stats["mean"] -
    range_stats["min"]
)

range_upper = (
    range_stats["max"] -
    range_stats["mean"]
)

plt.figure(figsize=(14,7))

plt.errorbar(
    range_stats["AngleCenter"],
    range_stats["mean"],
    yerr=[range_lower, range_upper],
    fmt='o-',
    capsize=5,
    linewidth=2
)

plt.title("Range vs Azimuth Angle")

plt.xlabel("Azimuth Angle (deg)")
plt.ylabel("Measured Range (m)")

plt.grid(True)

plt.savefig(
    plot_folder /
    "03_Range_vs_Angle.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==========================================================
# 4. VELOCITY VS ANGLE
# ==========================================================

vel_lower = (
    vel_stats["mean"] -
    vel_stats["min"]
)

vel_upper = (
    vel_stats["max"] -
    vel_stats["mean"]
)

plt.figure(figsize=(14,7))

plt.errorbar(
    vel_stats["AngleCenter"],
    vel_stats["mean"],
    yerr=[vel_lower, vel_upper],
    fmt='o-',
    capsize=5,
    linewidth=2
)

plt.axhline(
    y=0,
    color="red",
    linestyle="--",
    linewidth=2,
    label="Static Target"
)

plt.legend()

plt.title("Velocity vs Azimuth Angle")

plt.xlabel("Azimuth Angle (deg)")
plt.ylabel("Measured Velocity (m/s)")

plt.grid(True)

plt.savefig(
    plot_folder /
    "04_Velocity_vs_Angle.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==========================================================
# 5. AZIMUTH PERFORMANCE
# ==========================================================

plt.figure(figsize=(14,7))

plt.errorbar(
    azi_stats["AngleCenter"],
    azi_stats["mean"],
    yerr=azi_stats["std"],
    fmt='o-',
    capsize=5,
    linewidth=2
)

plt.plot(
    azi_stats["AngleCenter"],
    azi_stats["AngleCenter"],
    color="red",
    linestyle="--",
    linewidth=2,
    label="Ideal Response"
)

plt.legend()

plt.title("Azimuth Performance vs Reference Angle")

plt.xlabel("Reference Angle (deg)")
plt.ylabel("Measured Azimuth (deg)")

plt.grid(True)

plt.savefig(
    plot_folder /
    "05_Azimuth_Performance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==========================================================
# 6. ELEVATION PERFORMANCE
# ==========================================================

if elevation_col is not None:

    plt.figure(figsize=(14,7))

    plt.errorbar(
        elev_stats["AngleCenter"],
        elev_stats["mean"],
        yerr=elev_stats["std"],
        fmt='o-',
        capsize=5,
        linewidth=2
    )

    plt.title(
        "Elevation Performance vs Azimuth Angle"
    )

    plt.xlabel(
        "Azimuth Angle (deg)"
    )

    plt.ylabel(
        "Measured Elevation Angle (rad)"
    )

    plt.grid(True)

    plt.savefig(
        plot_folder /
        "06_Elevation_Performance.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()
# ==========================================================
# 7. KPI DASHBOARD
# ==========================================================

fig, axs = plt.subplots(
    2,
    3,
    figsize=(18,10)
)

# ----------------------------------------------------------
# Detection Rate
# ----------------------------------------------------------

axs[0,0].plot(
    detection_rate.index,
    detection_rate.values,
    marker='o',
    linewidth=2
)

axs[0,0].set_title("Detection Rate")
axs[0,0].set_xlabel("Azimuth (deg)")
axs[0,0].set_ylabel("%")
axs[0,0].grid(True)

# ----------------------------------------------------------
# RCS
# ----------------------------------------------------------

axs[0,1].plot(
    rcs_stats["AngleCenter"],
    rcs_stats["mean"],
    marker='o',
    linewidth=2
)

axs[0,1].set_title("RCS")
axs[0,1].set_xlabel("Azimuth (deg)")
axs[0,1].set_ylabel("dBsm")
axs[0,1].grid(True)

# ----------------------------------------------------------
# Range
# ----------------------------------------------------------

axs[0,2].plot(
    range_stats["AngleCenter"],
    range_stats["mean"],
    marker='o',
    linewidth=2
)

axs[0,2].set_title("Range")
axs[0,2].set_xlabel("Azimuth (deg)")
axs[0,2].set_ylabel("m")
axs[0,2].grid(True)

# ----------------------------------------------------------
# Velocity
# ----------------------------------------------------------

axs[1,0].plot(
    vel_stats["AngleCenter"],
    vel_stats["mean"],
    marker='o',
    linewidth=2
)

axs[1,0].axhline(
    y=0,
    color='red',
    linestyle='--',
    linewidth=2
)

axs[1,0].set_title("Velocity")
axs[1,0].set_xlabel("Azimuth (deg)")
axs[1,0].set_ylabel("m/s")
axs[1,0].grid(True)

# ----------------------------------------------------------
# Azimuth
# ----------------------------------------------------------

axs[1,1].errorbar(
    azi_stats["AngleCenter"],
    azi_stats["mean"],
    yerr=azi_stats["std"],
    fmt='o-',
    capsize=4
)

axs[1,1].plot(
    azi_stats["AngleCenter"],
    azi_stats["AngleCenter"],
    'r--'
)

axs[1,1].set_title("Azimuth Accuracy")
axs[1,1].set_xlabel("Reference Azimuth (deg)")
axs[1,1].set_ylabel("Measured Azimuth (deg)")
axs[1,1].grid(True)

# ----------------------------------------------------------
# Elevation
# ----------------------------------------------------------

if elevation_col is not None:

    axs[1,2].errorbar(
        elev_stats["AngleCenter"],
        elev_stats["mean"],
        yerr=elev_stats["std"],
        fmt='o-',
        capsize=4
    )

    axs[1,2].set_title("Elevation")
    axs[1,2].set_xlabel("Azimuth (deg)")
    axs[1,2].set_ylabel("Elevation (rad)")
    axs[1,2].grid(True)

else:

    axs[1,2].text(
        0.5,
        0.5,
        "No Elevation Data",
        ha="center",
        va="center",
        fontsize=14
    )

    axs[1,2].set_title("Elevation")

# ----------------------------------------------------------
# Save Dashboard
# ----------------------------------------------------------

plt.suptitle(
    "Radar Performance KPI Dashboard",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    plot_folder /
    "07_KPI_Dashboard.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()