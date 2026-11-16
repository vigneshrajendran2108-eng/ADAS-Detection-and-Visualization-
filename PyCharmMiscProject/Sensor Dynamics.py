import os
import pandas as pd
import numpy as np

input_folder = r"C:\Master Thesis\Test"
output_folder = r"CC:\Master Thesis\Test\CSV"

os.makedirs(output_folder, exist_ok=True)

all_results = []

for file_name in os.listdir(input_folder):

    if file_name.endswith(".h5"):

        file_path = os.path.join(input_folder, file_name)

        try:
            # Read cluster data
            cluster_df = pd.read_hdf(file_path, key="cluster_df")

            # Filter RangeRad between 1.5 and 2.5 meters
            filtered_cluster = cluster_df[
                (cluster_df["RangeRad"] >= 1.5) &
                (cluster_df["RangeRad"] <= 2.1)
            ].copy()

            if filtered_cluster.empty:
                continue

            # Calculate X and Y coordinates
            filtered_cluster["DistX"] = (
                filtered_cluster["RangeRad"] *
                np.cos(filtered_cluster["AzAng"])
            )

            filtered_cluster["DistY"] = (
                filtered_cluster["RangeRad"] *
                np.sin(filtered_cluster["AzAng"])
            )
            # Convert azimuth from radians to degrees
            filtered_cluster["AzDeg"] = np.degrees(
                filtered_cluster["AzAng"]
            )

            # Keep only -80° to +80°
            filtered_cluster = filtered_cluster[
                (filtered_cluster["AzDeg"] >= -90) &
                (filtered_cluster["AzDeg"] <= 90)
                ]

            # Timestamp from filename
            timestamp = file_name.replace(".h5", "")

            # Select required columns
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
                    "ReceivedSignalStrength"
                ]
            ].copy()

            result["Timestamp"] = timestamp
            result["SourceFile"] = file_name

            all_results.append(result)

        except Exception as e:
            print(f"Error reading {file_name}: {e}")

# Combine all data
if all_results:

    final_df = pd.concat(all_results, ignore_index=True)

    output_file = os.path.join(
        output_folder,
        "All_Clusters_1p5_to_2p1.csv"
    )

    final_df.to_csv(output_file, index=False)

    print("\nCombined CSV saved successfully!")
    print(f"Output File : {output_file}")
    print(f"Total Points: {len(final_df)}")

else:
    print("No cluster points found in the specified range.")