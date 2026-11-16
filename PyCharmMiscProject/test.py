import matplotlib
matplotlib.use("Agg")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================================
# REFERENCES
# ==========================================================

REFERENCE_RANGE = 2.0      # 2m (assuming RangeRad is cm)
REFERENCE_RCS = 10.0         # dBsm
REFERENCE_VELOCITY = 0.0

REFERENCE_LENGTH = 1.80       # m
REFERENCE_HEIGHT = 1.80      # m

# ==========================================================
# LOAD DATA
# ==========================================================

csv_file = r"D:\Master Thesis\Diamler Results\CSV\All_Clusters_1p5_to_2p1.csv"

df = pd.read_csv(csv_file)

plot_folder = Path(
    r"D:\Master Thesis\Diamler Results\CSV\Application_KPI"
)

plot_folder.mkdir(exist_ok=True)

# ==========================================================
# CLEAN DATA
# ==========================================================

df = df.dropna().copy()

# ==========================================================
# KPI CALCULATIONS
# ==========================================================

df["RangeError"] = (
    df["RangeRad"] - REFERENCE_RANGE
)

df["RCSError"] = (
    df["Rcs"] - REFERENCE_RCS
)

df["VelocityError"] = (
    df["VrelRad"] - REFERENCE_VELOCITY
)

if "ND280Angle" in df.columns:

    df["AzimuthError"] = (
        df["AzDeg"] -
        df["ND280Angle"]
    )

else:

    df["AzimuthError"] = np.nan

# ==========================================================
# PRINT KPI SUMMARY
# ==========================================================

print("=" * 60)

print("\nRange Error Statistics")
print(df["RangeError"].describe())

print("\nRCS Error Statistics")
print(df["RCSError"].describe())

print("\nVelocity Error Statistics")
print(df["VelocityError"].describe())

if "ND280Angle" in df.columns:
    print("\nAzimuth Error Statistics")
    print(df["AzimuthError"].describe())

print("=" * 60)

# ==========================================================
# 1. AZIMUTH ERROR VS ND280
# ==========================================================

if "ND280Angle" in df.columns:

    plt.figure(figsize=(12, 6))

    plt.scatter(
        df["ND280Angle"],
        df["AzimuthError"],
        s=10,
        alpha=0.6
    )

    plt.axhline(
        0,
        color="red",
        linestyle="--",
        label="Zero Error"
    )

    plt.title("Azimuth Error vs ND280 Angle")

    plt.xlabel("ND280 Angle (deg)")
    plt.ylabel("Azimuth Error (deg)")

    plt.grid(True)
    plt.legend()

    plt.savefig(
        plot_folder /
        "01_Azimuth_Error.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

# ==========================================================
# 2. RANGE ERROR
# ==========================================================

plt.figure(figsize=(12,6))

plt.plot(
    df["Timestamp"],
    df["RangeError"],
    color="blue"
)

plt.axhline(
    0,
    color="red",
    linestyle="--"
)

plt.title("Range Error")

plt.xlabel("Timestamp")
plt.ylabel("Measured Range - Reference Range")

plt.grid(True)

plt.savefig(
    plot_folder /
    "02_Range_Error.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==========================================================
# 3. RCS ERROR
# ==========================================================

plt.figure(figsize=(12,6))

plt.plot(
    df["Timestamp"],
    df["RCSError"],
    color="green"
)

plt.axhline(
    0,
    color="red",
    linestyle="--"
)

plt.title("RCS Error")

plt.xlabel("Timestamp")
plt.ylabel("Measured RCS - 10 dBsm")

plt.grid(True)

plt.savefig(
    plot_folder /
    "03_RCS_Error.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==========================================================
# 4. VELOCITY ERROR
# ==========================================================

plt.figure(figsize=(12,6))

plt.plot(
    df["Timestamp"],
    df["VelocityError"],
    color="purple"
)

plt.axhline(
    0,
    color="red",
    linestyle="--"
)

plt.title("Velocity Error")

plt.xlabel("Timestamp")
plt.ylabel("Measured Velocity - Reference Velocity")

plt.grid(True)

plt.savefig(
    plot_folder /
    "04_Velocity_Error.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==========================================================
# 5. WIDTH / HEIGHT COMPARISON
# ==========================================================

detected_width = (
    df["DistY"].max()
    -
    df["DistY"].min()
)

detected_height = (
    df["DistX"].max()
    -
    df["DistX"].min()
)

comparison = pd.DataFrame(
    {
        "Reference":[
            REFERENCE_LENGTH,
            REFERENCE_HEIGHT
        ],

        "Detected":[
            detected_length,
            detected_height
        ]
    },
    index=[
        "length",
        "Height"
    ]
)

ax = comparison.plot(
    kind="bar",
    figsize=(8,6)
)

plt.title(
    "Detected Dimensions vs Reference"
)

plt.ylabel("Meters")

for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.2f"
    )

plt.grid(True)

plt.tight_layout()

plt.savefig(
    plot_folder /
    "05_Dimension_Comparison.png",
    dpi=300
)

plt.close()

# ==========================================================
# 6. KPI DASHBOARD
# ==========================================================

fig, axs = plt.subplots(
    2,
    2,
    figsize=(14,10)
)

axs[0,0].hist(
    df["RangeError"],
    bins=30,
    color="steelblue"
)

axs[0,0].set_title(
    "Range Error"
)

axs[0,1].hist(
    df["RCSError"],
    bins=30,
    color="orange"
)

axs[0,1].set_title(
    "RCS Error"
)

axs[1,0].hist(
    df["VelocityError"],
    bins=30,
    color="green"
)

axs[1,0].set_title(
    "Velocity Error"
)

if "ND280Angle" in df.columns:

    axs[1,1].hist(
        df["AzimuthError"].dropna(),
        bins=30,
        color="purple"
    )

    axs[1,1].set_title(
        "Azimuth Error"
    )

plt.tight_layout()

plt.savefig(
    plot_folder /
    "06_KPI_Dashboard.png",
    dpi=300
)

plt.close()

# ==========================================================
# EXPORT KPI SUMMARY
# ==========================================================

summary = pd.DataFrame({
    "Metric":[
        "Range Error Mean",
        "Range Error Std",
        "RCS Error Mean",
        "RCS Error Std",
        "Velocity Error Mean",
        "Velocity Error Std"
    ],

    "Value":[
        df["RangeError"].mean(),
        df["RangeError"].std(),
        df["RCSError"].mean(),
        df["RCSError"].std(),
        df["VelocityError"].mean(),
        df["VelocityError"].std()
    ]
})

summary.to_csv(
    plot_folder /
    "KPI_Summary.csv",
    index=False
)

# ==========================================================
# DONE
# ==========================================================

print("=" * 60)
print("APPLICATION KPI ANALYSIS COMPLETE")
print(f"RESULTS SAVED TO: {plot_folder}")
print("=" * 60)

print("\nReferences Used:")
print(f"Range     : {REFERENCE_RANGE}")
print(f"RCS       : {REFERENCE_RCS} dBsm")
print(f"Velocity  : {REFERENCE_VELOCITY}")
print(f"Width     : {REFERENCE_LENGTH} m")
print(f"Height    : {REFERENCE_HEIGHT} m")