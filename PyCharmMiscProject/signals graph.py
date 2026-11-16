import matplotlib
matplotlib.use("Agg")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import mplfinance as mpf
from sklearn.cluster import DBSCAN
from scipy.spatial import ConvexHull

# ====================================================
# Load CSV
# ====================================================

csv_file = r"C:\New folder (2)\CSV\All_Clusters_1p5_to_2p1.csv"
df = pd.read_csv(csv_file)

# ====================================================
# Output Folder
# ====================================================

plot_folder = Path(r"C:\New folder (2)\CSV\plots")
plot_folder.mkdir(exist_ok=True)

# ====================================================
# Data Preparation
# ====================================================

df["Timestamp"] = pd.to_numeric(df["Timestamp"])
df = df.sort_values("Timestamp")

# Relative time for cleaner plots
df["Timestamp_rel"] = df["Timestamp"] - df["Timestamp"].min()

# ====================================================
# 1. Target Trajectory Colored by RCS
# ====================================================

plt.figure(figsize=(12, 6))

scatter = plt.scatter(
    df["DistY"],      # X Position
    df["DistX"],      # Y Position
    c=df["Rcs"],      # Color based on RCS
    cmap="viridis",
    s=30
)

plt.colorbar(scatter, label="RCS (dBsm)")

plt.title("Target Trajectory Colored by RCS")
plt.xlabel("Y Position (m)")
plt.ylabel("X Position (m)")
plt.axis("equal")
plt.grid(True)

plt.savefig(
    plot_folder / "Target_Trajectory_RCS.png",
    dpi=300
)
plt.close()

# ====================================================
# 2. RCS vs Time
# ====================================================

plt.figure(figsize=(12, 6))

plt.plot(
    df["Timestamp_rel"],
    df["Rcs"],
    color="purple",
    linewidth=1.5
)

plt.title("RCS vs Time")
plt.xlabel("Relative Time")
plt.ylabel("RCS (dBsm)")
plt.grid(True)

plt.savefig(
    plot_folder / "2_RCS_vs_Time.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ====================================================
# 4. Signal Strength vs Azimuth
# ====================================================

plt.figure(figsize=(12, 6))

plt.scatter(
    df["AzDeg"],
    df["ReceivedSignalStrength"],
    s=12,
    alpha=0.6
)

plt.title("Signal Strength vs Azimuth")
plt.xlabel("Azimuth Angle (deg)")
plt.ylabel("Received Signal Strength (dBm)")
plt.grid(True)

plt.savefig(plot_folder / "Signal_vs_Azimuth.png", dpi=300)
plt.close()

# ====================================================
# 5. DistX vs Azimuth
# ====================================================

plt.figure(figsize=(12, 6))

plt.scatter(
    df["AzDeg"],
    df["DistX"],      # Longitudinal X Position
    s=12,
    alpha=0.6
)

plt.title("X Position vs Azimuth")
plt.xlabel("Azimuth Angle (deg)")
plt.ylabel("X Position (m)")
plt.grid(True)

plt.savefig(
    plot_folder / "X_Position_vs_Azimuth.png",
    dpi=300
)

plt.close()

# ====================================================
# 5. DistY vs Azimuth
# ====================================================

plt.figure(figsize=(12, 6))

plt.scatter(
    df["AzDeg"],
    df["DistY"],
    s=12,
    alpha=0.6
)

plt.title("Y Position vs Azimuth")
plt.xlabel("Azimuth Angle (deg)")
plt.ylabel("Y Position (m)")
plt.grid(True)

plt.savefig(
    plot_folder / "Y_Position_vs_Azimuth.png",
    dpi=300
)

plt.close()



# ====================================================
# 6. Azimuth vs Time
# ====================================================

plt.figure(figsize=(12, 6))

plt.plot(
    df["Timestamp_rel"],
    df["AzDeg"],
    color="green",
    linewidth=1.5
)

plt.title("Azimuth Angle vs Time")
plt.xlabel("Relative Time")
plt.ylabel("Azimuth Angle (deg)")
plt.grid(True)

plt.savefig(
    plot_folder / "03_Azimuth_vs_Time.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()



# ====================================================
# Calculate Detection Range Using Pythagoras Theorem
# ====================================================

df["Range_Pythagoras"] = np.sqrt(
    df["DistX"]**2 +
    df["DistY"]**2
)

# ====================================================
# Bubble Chart: Calculated Detection Range vs Azimuth
# Bubble Size = Signal Strength
# ====================================================

plt.figure(figsize=(12, 8))

signal = df["ReceivedSignalStrength"]

# Normalize Signal Strength for Bubble Size
bubble_size = (
    (signal - signal.min()) /
    (signal.max() - signal.min())
) * 50 + 10

scatter = plt.scatter(
    df["AzDeg"],                    # X-axis
    df["Range_Pythagoras"],         # Y-axis (Pythagoras Range)
    s=bubble_size,                  # Bubble Size
    c=signal,                       # Bubble Color
    cmap="viridis",
    alpha=0.7,
    edgecolors="black",
    linewidths=0.3
)

cbar = plt.colorbar(scatter)
cbar.set_label("Received Signal Strength (dBm)")

plt.title(
    "Calculated Detection Range vs Azimuth Angle"
)

plt.xlabel(
    "Azimuth Angle (deg)"
)

plt.ylabel(
    "Calculated Detection Range (m)"
)

plt.grid(True)

plt.savefig(
    plot_folder / "Calculated_Range_vs_Azimuth_Signal_Bubble.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ====================================================
#11. Detection Range Distribution
# Single Box Plot
# ====================================================

plt.figure(figsize=(4, 8))

box = plt.boxplot(
    df["RangeRad"].dropna(),
    orientation="vertical",
    patch_artist=True,
    widths=0.4
)

# Style
for patch in box['boxes']:
    patch.set_facecolor("skyblue")

plt.title("Detection Range Distribution")
plt.ylabel("Detection Range (m)")
plt.xticks([])

plt.grid(True, axis="y", linestyle="--", alpha=0.7)

# Show min and max values
range_min = df["RangeRad"].min()
range_max = df["RangeRad"].max()

plt.text(
    1.1,
    range_max,
    f"Max = {range_max:.2f} m"
)

plt.text(
    1.1,
    range_min,
    f"Min = {range_min:.2f} m"
)

plt.savefig(
    plot_folder / "Detection_Range_Distribution.png",
    dpi=300,
    bbox_inches="tight"
)
# ==========================================================
# Use only valid XY points
# ==========================================================

points = df[["DistY", "DistX"]].dropna().values

# ==========================================================
# DBSCAN Clustering
# ==========================================================

# ==========================================================
# DBSCAN Clustering
# ==========================================================

dbscan = DBSCAN(
    eps=0.40,          # adjust if needed
    min_samples=8
)

labels = dbscan.fit_predict(points)

df = df.loc[df[["DistY", "DistX"]].dropna().index].copy()
df["ClusterID"] = labels

# ==========================================================
# Plot Setup
# ==========================================================

plt.figure(figsize=(14, 10))

# ==========================================================
# Sensor Position
# ==========================================================

plt.scatter(
    0,
    0,
    marker="^",
    s=500,
    color="red",
    label="SRR630 Sensor",
    zorder=10
)

# ==========================================================
# Plot Raw Points
# ==========================================================

unique_clusters = sorted(df["ClusterID"].unique())

colors = plt.cm.tab20(
    np.linspace(0, 1, len(unique_clusters))
)

object_counter = 1

# ==========================================================
# Process Each Cluster
# ==========================================================

for color, cluster_id in zip(colors, unique_clusters):

    # Ignore DBSCAN noise
    if cluster_id == -1:
        continue

    cluster = df[
        df["ClusterID"] == cluster_id
    ]

    if len(cluster) < 4:
        continue

    x = cluster["DistY"].values
    y = cluster["DistX"].values

    # ------------------------------------------------------
    # Scatter Cluster Points
    # ------------------------------------------------------

    plt.scatter(
        x,
        y,
        s=15,
        color=color,
        alpha=0.7
    )

    # ------------------------------------------------------
    # Convex Hull Polygon
    # ------------------------------------------------------

    try:

        xy = np.column_stack((x, y))

        hull = ConvexHull(xy)

        hull_points = xy[hull.vertices]

        hull_points = np.vstack(
            [hull_points, hull_points[0]]
        )

        plt.plot(
            hull_points[:, 0],
            hull_points[:, 1],
            color=color,
            linewidth=2
        )

        plt.fill(
            hull_points[:, 0],
            hull_points[:, 1],
            color=color,
            alpha=0.15
        )

    except Exception:
        pass

    # ------------------------------------------------------
    # Object Centroid
    # ------------------------------------------------------

    centroid_x = np.mean(x)
    centroid_y = np.mean(y)

    plt.scatter(
        centroid_x,
        centroid_y,
        marker="X",
        s=200,
        color="black",
        zorder=20
    )

    # ------------------------------------------------------
    # Object Statistics
    # ------------------------------------------------------

    mean_range = cluster["RangeRad"].mean()

    mean_rcs = cluster["Rcs"].mean()

    # ------------------------------------------------------
    # Label Object
    # ------------------------------------------------------

    label_text = (
        f"Obj-{object_counter}\n"
        f"Pts={len(cluster)}\n"
        f"R={mean_range:.1f}\n"
        f"RCS={mean_rcs:.1f}"
    )

    plt.annotate(
        label_text,
        (centroid_x, centroid_y),
        fontsize=8,
        bbox=dict(
            facecolor="white",
            alpha=0.8
        )
    )

    object_counter += 1

# ==========================================================
# Vehicle / Sensor Visualization
# ==========================================================

vehicle_width = 2.0
vehicle_length = 4.5

vehicle_x = [
    -vehicle_width / 2,
    vehicle_width / 2,
    vehicle_width / 2,
    -vehicle_width / 2,
    -vehicle_width / 2
]

vehicle_y = [
    -vehicle_length,
    -vehicle_length,
    0,
    0,
    -vehicle_length
]

plt.plot(
    vehicle_x,
    vehicle_y,
    color="black",
    linewidth=2
)

# ==========================================================
# Plot Formatting
# ==========================================================

plt.title(
    "SRR630 Cluster Aggregation Using DBSCAN + Convex Hull"
)

plt.xlabel(
    "Lateral Position Y (m)"
)

plt.ylabel(
    "Longitudinal Position X (m)"
)

plt.grid(True)

plt.axis("equal")

plt.legend()

plt.tight_layout()

# ==========================================================
# Save
# ==========================================================

output_file = (
    r"D:\Master Thesis\Diamler Results\CSV\plots"
    r"\Cluster_Object_Polygons.png"
)


plt.close()

# ====================================================
# Done
# ====================================================

print("==================================")
print("All plots generated successfully")
print(f"Saved in: {plot_folder}")
print("==================================")
