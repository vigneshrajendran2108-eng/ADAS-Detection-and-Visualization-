import os
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.cluster import DBSCAN
from scipy.spatial import ConvexHull

# ==========================================================
# USER SETTINGS
# ==========================================================

from tkinter import Tk
from tkinter.filedialog import askdirectory

Tk().withdraw()

INPUT_FOLDER = askdirectory(
    title=r"D:\Master Thesis\Diamler Results"
)

OUTPUT_FOLDER = os.path.join(
    INPUT_FOLDER,
    "Results"
)

CSV_FOLDER = os.path.join(
    OUTPUT_FOLDER,
    "CSV"
)

BASIC_PLOT_FOLDER = os.path.join(
    OUTPUT_FOLDER,
    "Basic_Plots"
)

KPI_FOLDER = os.path.join(
    OUTPUT_FOLDER,
    "KPI_Plots"
)

os.makedirs(CSV_FOLDER, exist_ok=True)
os.makedirs(BASIC_PLOT_FOLDER, exist_ok=True)
os.makedirs(KPI_FOLDER, exist_ok=True)

CSV_FILE = os.path.join(
    CSV_FOLDER,
    "All_Clusters_1p5_to_2p1.csv"
)


# ==========================================================
# STEP 1
# EXTRACT H5 DATA
# ==========================================================

def extract_h5_data():

    print("\nReading H5 Files...")

    all_results = []

    for file_name in os.listdir(INPUT_FOLDER):

        if not file_name.endswith(".h5"):
            continue

        file_path = os.path.join(
            INPUT_FOLDER,
            file_name
        )

        try:

            cluster_df = pd.read_hdf(
                file_path,
                key="cluster_df"
            )

            filtered_cluster = cluster_df[
                (cluster_df["RangeRad"] >= 1.5)
                &
                (cluster_df["RangeRad"] <= 2.1)
            ].copy()

            if filtered_cluster.empty:
                continue

            filtered_cluster["DistX"] = (
                filtered_cluster["RangeRad"]
                *
                np.cos(filtered_cluster["AzAng"])
            )

            filtered_cluster["DistY"] = (
                filtered_cluster["RangeRad"]
                *
                np.sin(filtered_cluster["AzAng"])
            )

            filtered_cluster["AzDeg"] = np.degrees(
                filtered_cluster["AzAng"]
            )

            filtered_cluster = filtered_cluster[
                (filtered_cluster["AzDeg"] >= -90)
                &
                (filtered_cluster["AzDeg"] <= 90)
            ]

            timestamp = file_name.replace(
                ".h5",
                ""
            )

            result = filtered_cluster[
                [
                    "DistX",
                    "DistY",
                    "ElevAng",
                    "RangeRad",
                    "AzAng",
                    "AzDeg",
                    "VrelRad",
                    "Rcs",
                    "Snr",
                    "ReceivedSignalStrength",
                ]
            ].copy()

            result["Timestamp"] = timestamp
            result["SourceFile"] = file_name

            all_results.append(result)

            print(
                f"Processed: {file_name}"
            )

        except Exception as e:

            print(
                f"Error reading "
                f"{file_name} : {e}"
            )

    if len(all_results) == 0:

        raise ValueError(
            "No valid cluster data found."
        )

    final_df = pd.concat(
        all_results,
        ignore_index=True
    )

    final_df.to_csv(
        CSV_FILE,
        index=False
    )

    print(f"\nCSV Saved:\n{CSV_FILE}")


def cluster_plot(df):

    print("\nCreating Cluster Analysis...")

    # ======================================================
    # Prepare Data
    # ======================================================

    points = df[["DistY", "DistX"]].dropna().values

    dbscan = DBSCAN(
        eps=0.40,
        min_samples=8
    )

    labels = dbscan.fit_predict(points)

    df_cluster = df.loc[
        df[["DistY", "DistX"]].dropna().index
    ].copy()

    df_cluster["ClusterID"] = labels

    # ======================================================
    # Plot Setup
    # ======================================================

    plt.figure(figsize=(14, 10))

    plt.scatter(
        0,
        0,
        marker="^",
        s=500,
        color="red",
        label="SRR630 Sensor",
        zorder=10
    )

    unique_clusters = sorted(
        df_cluster["ClusterID"].unique()
    )

    colors = plt.cm.tab20(
        np.linspace(
            0,
            1,
            len(unique_clusters)
        )
    )

    object_counter = 1

    # ======================================================
    # Process Clusters
    # ======================================================

    for color, cluster_id in zip(
        colors,
        unique_clusters
    ):

        # Ignore Noise
        if cluster_id == -1:
            continue

        cluster = df_cluster[
            df_cluster["ClusterID"] == cluster_id
        ]

        if len(cluster) < 4:
            continue

        x = cluster["DistY"].values
        y = cluster["DistX"].values

        # --------------------------------------------------
        # Scatter Cluster Points
        # --------------------------------------------------

        plt.scatter(
            x,
            y,
            s=15,
            color=color,
            alpha=0.7
        )

        # --------------------------------------------------
        # Convex Hull Polygon
        # --------------------------------------------------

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

        # --------------------------------------------------
        # Object Centroid
        # --------------------------------------------------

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

        # --------------------------------------------------
        # Object Statistics
        # --------------------------------------------------

        mean_range = cluster["RangeRad"].mean()

        mean_rcs = cluster["Rcs"].mean()

        label_text = (
            f"Obj-{object_counter}\n"
            f"Pts={len(cluster)}\n"
            f"Range={mean_range:.2f} m\n"
            f"RCS={mean_rcs:.2f} dBsm"
        )

        plt.annotate(
            label_text,
            (centroid_x, centroid_y),
            fontsize=8,
            bbox=dict(
                facecolor="white",
                alpha=0.8,
                edgecolor="black"
            )
        )

        object_counter += 1

    # ======================================================
    # Vehicle Visualization
    # ======================================================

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

    # ======================================================
    # Formatting
    # ======================================================

    plt.title(
        "SRR630 Cluster Aggregation Using DBSCAN + Convex Hull"
    )

    plt.xlabel(
        "Lateral Position Y (m)"
    )

    plt.ylabel(
        "Longitudinal Position X (m)"
    )

    plt.axis("equal")

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    # ======================================================
    # Save Figure
    # ======================================================

    plt.savefig(
        os.path.join(
            BASIC_PLOT_FOLDER,
            "Cluster_Object_Polygons.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        "Cluster analysis plot saved successfully."
    )

# ==========================================================
# STEP 2
# BASIC PLOTS
# ==========================================================

def basic_plots(df):

    print("\nCreating Basic Plots...")

    df["Timestamp"] = pd.to_numeric(
        df["Timestamp"]
    )

    df = df.sort_values(
        "Timestamp"
    )

    df["Timestamp_rel"] = (
        df["Timestamp"]
        -
        df["Timestamp"].min()
    )

    # ------------------------------------------------------
    # Target Trajectory
    # ------------------------------------------------------

    plt.figure(figsize=(12,6))

    scatter = plt.scatter(
        df["DistY"],
        df["DistX"],
        c=df["Rcs"],
        cmap="viridis",
        s=30
    )

    plt.colorbar(
        scatter,
        label="RCS (dBsm)"
    )

    plt.title(
        "Target Trajectory Colored by RCS"
    )

    plt.xlabel("Y Position (m)")
    plt.ylabel("X Position (m)")
    plt.grid(True)

    plt.savefig(
        os.path.join(
            BASIC_PLOT_FOLDER,
            "Target_Trajectory_RCS.png"
        ),
        dpi=300
    )

    plt.close()

    # ------------------------------------------------------
    # RCS vs Time
    # ------------------------------------------------------

    plt.figure(figsize=(12,6))

    plt.plot(
        df["Timestamp_rel"],
        df["Rcs"]
    )

    plt.title("RCS vs Time")
    plt.xlabel("Time")
    plt.ylabel("RCS")

    plt.grid(True)

    plt.savefig(
        os.path.join(
            BASIC_PLOT_FOLDER,
            "RCS_vs_Time.png"
        ),
        dpi=300
    )

    plt.close()

    # ------------------------------------------------------
    # Signal vs Azimuth
    # ------------------------------------------------------

    plt.figure(figsize=(12,6))

    plt.scatter(
        df["AzDeg"],
        df["ReceivedSignalStrength"],
        s=10
    )

    plt.title(
        "Signal Strength vs Azimuth"
    )

    plt.xlabel("Azimuth")
    plt.ylabel("Signal Strength")

    plt.grid(True)

    plt.savefig(
        os.path.join(
            BASIC_PLOT_FOLDER,
            "Signal_vs_Azimuth.png"
        ),
        dpi=300
    )

    plt.close()
    # ------------------------------------------------------
    # XPosition vs Azimuth
    # ------------------------------------------------------


    plt.figure(figsize=(12, 6))

    plt.scatter(
        df["AzDeg"],
        df["DistX"],
        s=12,
        alpha=0.6
    )

    plt.title("X Position vs Azimuth")
    plt.xlabel("Azimuth Angle (deg)")
    plt.ylabel("X Position (m)")
    plt.grid(True)

    plt.savefig(
        os.path.join(
            BASIC_PLOT_FOLDER,
            "X_Position_vs_Azimuth.png"
        ),
        dpi=300
    )

    plt.close()

    # ------------------------------------------------------
    # YPosition vs Azimuth
    # ------------------------------------------------------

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
        os.path.join(
            BASIC_PLOT_FOLDER,
            "Y_Position_vs_Azimuth.png"
        ),
        dpi=300
    )

    plt.close()

    # ------------------------------------------------------
    #  Azimuth Vs Time
    # ------------------------------------------------------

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
        os.path.join(
            BASIC_PLOT_FOLDER,
            "Azimuth_vs_Time.png"
        ),
        dpi=300
    )

    plt.close()

    # ------------------------------------------------------
    # Pythagoras Range
    # ------------------------------------------------------

    df["Range_Pythagoras"] = np.sqrt(
        df["DistX"] ** 2 +
        df["DistY"] ** 2
    )

    # ------------------------------------------------------
    # Range vs Azimuth Bubble Plot
    # ------------------------------------------------------

    plt.figure(figsize=(12, 8))

    signal = df["ReceivedSignalStrength"]

    bubble_size = (
                          (signal - signal.min())
                          /
                          (signal.max() - signal.min())
                  ) * 50 + 10

    scatter = plt.scatter(
        df["AzDeg"],
        df["Range_Pythagoras"],
        s=bubble_size,
        c=signal,
        cmap="viridis",
        alpha=0.7,
        edgecolors="black",
        linewidths=0.3
    )

    cbar = plt.colorbar(scatter)

    cbar.set_label(
        "Received Signal Strength (dBm)"
    )

    plt.title(
        "Calculated Detection Range vs Azimuth"
    )

    plt.xlabel(
        "Azimuth Angle (deg)"
    )

    plt.ylabel(
        "Range (m)"
    )

    plt.grid(True)

    plt.savefig(
        os.path.join(
            BASIC_PLOT_FOLDER,
            "Calculated_Range_vs_Azimuth_Bubble.png"
        ),
        dpi=300
    )

    plt.close()

    # ------------------------------------------------------
    # Detection Range Distribution
    # ------------------------------------------------------

    plt.figure(figsize=(5, 8))

    box = plt.boxplot(
        df["RangeRad"].dropna(),
        patch_artist=True
    )

    for patch in box["boxes"]:
        patch.set_facecolor(
            "skyblue"
        )

    plt.title(
        "Detection Range Distribution"
    )

    plt.ylabel(
        "Range (m)"
    )

    plt.grid(
        True,
        axis="y",
        linestyle="--"
    )

    plt.savefig(
        os.path.join(
            BASIC_PLOT_FOLDER,
            "Detection_Range_Distribution.png"
        ),
        dpi=300
    )

    plt.close()



# ==========================================================
# STEP 3
# DBSCAN CLUSTER PLOT
# ==========================================================

def cluster_plot(df):

    print("\nCreating Cluster Analysis...")

    points = df[["DistY", "DistX"]].dropna().values

    dbscan = DBSCAN(
        eps=0.70,
        min_samples=8
    )

    labels = dbscan.fit_predict(points)

    df_cluster = df.loc[
        df[["DistY", "DistX"]].dropna().index
    ].copy()

    df_cluster["ClusterID"] = labels

    plt.figure(figsize=(14, 10))

    plt.scatter(
        0,
        0,
        marker="^",
        s=220,
        color="red",
        label="SRR630 Sensor",
        zorder=50
    )

    unique_clusters = sorted(
        df_cluster["ClusterID"].unique()
    )

    object_counter = 1

    for cluster_id in unique_clusters:

        if cluster_id == -1:
            continue

        cluster = df_cluster[
            df_cluster["ClusterID"] == cluster_id
        ]

        if len(cluster) < 4:
            continue

        x = cluster["DistY"].values
        y = cluster["DistX"].values

        plt.scatter(
            x,
            y,
            s=8,
            color="#1f77b4",
            alpha=0.85
        )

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
                color="#1f77b4",
                linewidth=2
            )

            plt.fill(
                hull_points[:, 0],
                hull_points[:, 1],
                color="#1f77b4",
                alpha=0.18
            )

        except Exception:
            pass

        centroid_x = np.mean(x)
        centroid_y = np.mean(y)

        plt.scatter(
            centroid_x,
            centroid_y,
            marker="X",
            s=120,
            color="black",
            zorder=100
        )

        mean_range = cluster["RangeRad"].mean()
        mean_rcs = cluster["Rcs"].mean()

        label_text = (
            f"Obj-{object_counter}\n"
            f"Pts={len(cluster)}\n"
            f"R={mean_range:.2f}\n"
            f"RCS={mean_rcs:.1f}"
        )

        plt.annotate(
            label_text,
            (centroid_x, centroid_y),
            xytext=(15, 10),
            textcoords="offset points",
            fontsize=7,
            bbox=dict(
                facecolor="white",
                edgecolor="black",
                alpha=0.9
            )
        )

        object_counter += 1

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
        linewidth=1.5
    )

    plt.title(
        "SRR630 Cluster Aggregation Using DBSCAN + Convex Hull",
        fontsize=10
    )

    plt.xlabel("Lateral Position Y (m)")
    plt.ylabel("Longitudinal Position X (m)")

    plt.grid(True, alpha=0.4)

    plt.axis("equal")

    plt.xlim(-5, 5)
    plt.ylim(-4.7, 2.1)

    plt.legend(loc="upper right")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            BASIC_PLOT_FOLDER,
            "Cluster_Object_Polygons.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Cluster analysis plot saved successfully.")
# ==========================================================
# STEP 4
# KPI PLOTS
# ==========================================================

def kpi_plots(df):

    print(
        "\nCreating KPI Analysis..."
    )

    df = df.dropna(
        subset=[
            "AzDeg",
            "RangeRad",
            "VrelRad",
            "Rcs"
        ]
    )

    df["AngleCenter"] = (
        np.round(
            df["AzDeg"] / 2
        ) * 2
    )

    detection_rate = (
        df.groupby(
            "AngleCenter"
        ).size()
    )

    detection_rate = (
        detection_rate
        /
        detection_rate.max()
    ) * 100

    rcs_stats = (
        df.groupby(
            "AngleCenter"
        )["Rcs"]
        .mean()
        .reset_index()
    )

    range_stats = (
        df.groupby(
            "AngleCenter"
        )["RangeRad"]
        .mean()
        .reset_index()
    )

    vel_stats = (
        df.groupby(
            "AngleCenter"
        )["VrelRad"]
        .mean()
        .reset_index()
    )
    azi_stats = (
        df.groupby("AngleCenter")["AzDeg"]
        .agg(["mean", "std"])
        .reset_index()
    )

    # Azimuth Performance

    plt.figure(figsize=(14, 7))

    plt.errorbar(
        azi_stats["AngleCenter"],
        azi_stats["mean"],
        yerr=azi_stats["std"],
        fmt='o-',
        capsize=5
    )

    plt.plot(
        azi_stats["AngleCenter"],
        azi_stats["AngleCenter"],
        'r--',
        label="Ideal Response"
    )

    plt.legend()

    plt.title(
        "Azimuth Performance"
    )

    plt.xlabel(
        "Reference Angle (deg)"
    )

    plt.ylabel(
        "Measured Azimuth (deg)"
    )

    plt.grid(True)

    plt.savefig(
        os.path.join(
            KPI_FOLDER,
            "05_Azimuth_Performance.png"
        ),
        dpi=300
    )

    plt.close()

    # Elevation Performance
    if "ElevAng" in df.columns:
        elev_stats = (
            df.groupby("AngleCenter")["ElevAng"]
            .agg(["mean", "std"])
            .reset_index()
        )

        plt.figure(figsize=(14, 7))

        plt.errorbar(
            elev_stats["AngleCenter"],
            elev_stats["mean"],
            yerr=elev_stats["std"],
            fmt="o-"
        )

        plt.title(
            "Elevation Performance"
        )

        plt.xlabel(
            "Azimuth (deg)"
        )

        plt.ylabel(
            "Elevation (rad)"
        )

        plt.grid(True)

        plt.savefig(
            os.path.join(
                KPI_FOLDER,
                "06_Elevation_Performance.png"
            ),
            dpi=300
        )

        plt.close()


    # Detection Rate

    plt.figure(figsize=(12,6))

    plt.plot(
        detection_rate.index,
        detection_rate.values,
        marker="o"
    )

    plt.grid(True)

    plt.title(
        "Detection Rate vs Angle"
    )

    plt.savefig(
        os.path.join(
            KPI_FOLDER,
            "01_DetectionRate_vs_Angle.png"
        ),
        dpi=300
    )

    plt.close()

    # RCS

    plt.figure(figsize=(12,6))

    plt.plot(
        rcs_stats["AngleCenter"],
        rcs_stats["Rcs"],
        marker="o"
    )

    plt.grid(True)

    plt.title(
        "RCS vs Angle"
    )

    plt.savefig(
        os.path.join(
            KPI_FOLDER,
            "02_RCS_vs_Angle.png"
        ),
        dpi=300
    )

    plt.close()

    # Range

    plt.figure(figsize=(12,6))

    plt.plot(
        range_stats["AngleCenter"],
        range_stats["RangeRad"],
        marker="o"
    )

    plt.grid(True)

    plt.title(
        "Range vs Angle"
    )

    plt.savefig(
        os.path.join(
            KPI_FOLDER,
            "03_Range_vs_Angle.png"
        ),
        dpi=300
    )

    plt.close()

    # Velocity

    plt.figure(figsize=(12,6))

    plt.plot(
        vel_stats["AngleCenter"],
        vel_stats["VrelRad"],
        marker="o"
    )

    plt.axhline(
        y=0,
        color="red"
    )

    plt.grid(True)

    plt.title(
        "Velocity vs Angle"
    )

    plt.savefig(
        os.path.join(
            KPI_FOLDER,
            "04_Velocity_vs_Angle.png"
        ),
        dpi=300
    )

    plt.close()

    # KPI DashBoard

    fig, axs = plt.subplots(
        2,
        3,
        figsize=(18, 10)
    )

    axs[0, 0].plot(
        detection_rate.index,
        detection_rate.values
    )

    axs[0, 0].set_title(
        "Detection Rate"
    )

    axs[0, 1].plot(
        rcs_stats["AngleCenter"],
        rcs_stats["Rcs"]
    )

    axs[0, 1].set_title(
        "RCS"
    )

    axs[0, 2].plot(
        range_stats["AngleCenter"],
        range_stats["RangeRad"]
    )

    axs[0, 2].set_title(
        "Range"
    )

    axs[1, 0].plot(
        vel_stats["AngleCenter"],
        vel_stats["VrelRad"]
    )

    axs[1, 0].axhline(
        y=0,
        color="red"
    )

    axs[1, 0].set_title(
        "Velocity"
    )

    axs[1, 1].plot(
        azi_stats["AngleCenter"],
        azi_stats["mean"]
    )

    axs[1, 1].set_title(
        "Azimuth Accuracy"
    )

    if "ElevAng" in df.columns:
        axs[1, 2].plot(
            elev_stats["AngleCenter"],
            elev_stats["mean"]
        )

        axs[1, 2].set_title(
            "Elevation"
        )

    plt.suptitle(
        "Radar Performance KPI Dashboard",
        fontsize=16,
        fontweight="bold"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            KPI_FOLDER,
            "07_KPI_Dashboard.png"
        ),
        dpi=300
    )

    plt.close()

# ==========================================================
# MAIN
# ==========================================================

def main():

    extract_h5_data()

    df = pd.read_csv(
        CSV_FILE
    )

    basic_plots(df)

    cluster_plot(df)

    kpi_plots(df)

    print("\n=================================")
    print("ALL ANALYSIS COMPLETE")
    print("=================================")
    print(
        f"Results Folder:\n{OUTPUT_FOLDER}"
    )

if __name__ == "__main__":
    main()