import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load CSV
csv_file = r"D:\Master Thesis\Final transfer Result\CSV"
df = pd.read_csv(csv_file)

# Output folder
plot_folder = Path(r"D:\Master Thesis\Final transfer Result\CSV\plots")
plot_folder.mkdir(exist_ok=True)

plt.figure(figsize=(10, 8))
scatter = plt.scatter(
    df["DistX"],
    df["DistY"],
    c=df["Timestamp"],
    cmap="viridis",
    s=15
)
plt.colorbar(scatter, label="Timestamp")
plt.title("Target Trajectory")
plt.xlabel("X Position (m)")
plt.ylabel("Y Position (m)")
plt.grid(True)
plt.axis("equal")
plt.savefig(plot_folder / "Target_Trajectory.png", dpi=300)
plt.close()

plt.figure(figsize=(12, 5))
plt.plot(
df["Timestamp"],
      df["AzDeg"]
)
plt.title("Target Angle vs Time")
plt.xlabel("Timestamp")
plt.ylabel("Azimuth Angle (deg)")
plt.grid(True)
plt.savefig(plot_folder / "Target_vs_Azimuth.png", dpi=300)
plt.close()
# ====================================================
# 1. Cluster Map (X-Y)
# ====================================================
plt.figure(figsize=(10, 6))
plt.scatter(df["DistX"], df["DistY"], s=10)
plt.title("All Clusters (X-Y Position)")
plt.xlabel("DistX (m)")
plt.ylabel("DistY (m)")
plt.grid(True)
plt.axis("equal")
plt.savefig(plot_folder / "Cluster_Map_XY.png", dpi=300)
plt.close()

# ====================================================
# 2. Azimuth vs Signal Strength
# ====================================================
plt.figure(figsize=(12, 6))
plt.scatter(
    df["AzDeg"],
    df["ReceivedSignalStrength"],
    s=10,
    alpha=0.6
)
plt.title("Signal Strength vs Azimuth")
plt.xlabel("Azimuth Angle (deg)")
plt.ylabel("Received Signal Strength (dBm)")
plt.xlim(-80, 80)
plt.grid(True)
plt.savefig(plot_folder / "Signal_vs_Azimuth.png", dpi=300)
plt.close()

# ====================================================
# 3. Range vs Azimuth
# ====================================================
plt.figure(figsize=(12, 6))
plt.scatter(
    df["AzDeg"],
    df["RangeRad"],
    s=10,
    alpha=0.6
)
plt.title("Range vs Azimuth")
plt.xlabel("Azimuth Angle (deg)")
plt.ylabel("Range (m)")
plt.xlim(-80, 80)
plt.grid(True)
plt.savefig(plot_folder / "Range_vs_Azimuth.png", dpi=300)
plt.close()

# ====================================================
# 4. Range vs Signal Strength
# ====================================================
plt.figure(figsize=(10, 6))
plt.scatter(
    df["RangeRad"],
    df["ReceivedSignalStrength"],
    s=10,
    alpha=0.6
)
plt.title("Range vs Signal Strength")
plt.xlabel("Range (m)")
plt.ylabel("Received Signal Strength (dBm)")
plt.grid(True)
plt.savefig(plot_folder / "Range_vs_Signal.png", dpi=300)
plt.close()

# ====================================================
# 5. Signal Strength over Time
# ====================================================
df["Timestamp"] = pd.to_numeric(df["Timestamp"])
df = df.sort_values("Timestamp")

plt.figure(figsize=(12, 6))
plt.plot(
    df["Timestamp"],
    df["ReceivedSignalStrength"],
    linewidth=1
)
plt.title("Signal Strength over Time")
plt.xlabel("Timestamp")
plt.ylabel("Received Signal Strength (dBm)")
plt.grid(True)
plt.savefig(plot_folder / "Signal_Trend.png", dpi=300)
plt.close()

# ====================================================
# 6. RCS Colored Cluster Map
# ====================================================
plt.figure(figsize=(10, 6))
scatter = plt.scatter(
    df["DistX"],
    df["DistY"],
    c=df["Rcs"],
    cmap="viridis",
    s=15
)

plt.colorbar(scatter, label="RCS")
plt.title("Cluster Map Colored by RCS")
plt.xlabel("DistX (m)")
plt.ylabel("DistY (m)")
plt.grid(True)
plt.axis("equal")
plt.savefig(plot_folder / "Cluster_Map_RCS.png", dpi=300)
plt.close()

print("==================================")
print("All plots generated successfully")
print(f"Saved in: {plot_folder}")
print("==================================")