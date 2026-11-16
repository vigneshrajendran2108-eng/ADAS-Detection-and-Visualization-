import os
import pandas as pd
import numpy as np

input_folder = r"D:\Master Thesis\Diamler sample Result"
output_folder = r"D:\Master Thesis\Diamler sample Result\CSV"

os.makedirs(output_folder, exist_ok=True)

all_results = []

for file_name in os.listdir(input_folder):

    if not file_name.endswith(".h5"):
        continue

    try:
        file_path = os.path.join(input_folder, file_name)

        cluster_df = pd.read_hdf(file_path, key="cluster_df")
        meta_df = pd.read_hdf(file_path, key="meta_df")

        nd280 = float(meta_df["ND280Angle"].iloc[0])

        # Convert azimuth from radians to degrees
        cluster_df["AzDeg"] = np.degrees(cluster_df["AzAng"])

        # Angle difference to ND280
        cluster_df["AngleError"] = np.abs(
            (cluster_df["AzDeg"] - nd280 + 180) % 360 - 180
        )

        # Keep clusters within ±10°
        filtered_cluster = cluster_df[
            cluster_df["AngleError"] <= 10
        ].copy()

        if filtered_cluster.empty:
            continue

        # Cartesian coordinates
        filtered_cluster["DistX"] = (
            filtered_cluster["RangeRad"]
            * np.cos(filtered_cluster["AzAng"])
        )

        filtered_cluster["DistY"] = (
            filtered_cluster["RangeRad"]
            * np.sin(filtered_cluster["AzAng"])
        )

        result = pd.DataFrame({
            "Timestamp": [file_name.replace(".h5", "")],
            "SourceFile": [file_name],
            "ND280Angle": [nd280],
            "ClusterCount": [len(filtered_cluster)],
            "DistX": [filtered_cluster["DistX"].mean()],
            "DistY": [filtered_cluster["DistY"].mean()],
            "RangeRad": [filtered_cluster["RangeRad"].mean()],
            "AzDeg": [filtered_cluster["AzDeg"].mean()],
            "VrelRad": [filtered_cluster["VrelRad"].mean()],
            "Rcs": [filtered_cluster["Rcs"].mean()],
            "Snr": [filtered_cluster["Snr"].mean()],
            "ReceivedSignalStrength": [
                filtered_cluster["ReceivedSignalStrength"].mean()
            ]
        })

        all_results.append(result)

        print(
            f"{file_name} | "
            f"ND280={nd280:.2f} | "
            f"Clusters={len(filtered_cluster)}"
        )

    except Exception as e:
        print(f"Error processing {file_name}: {e}")

if all_results:

    final_df = pd.concat(all_results, ignore_index=True)

    output_file = os.path.join(
        output_folder,
        "Reflector_Objects.csv"
    )

    final_df.to_csv(output_file, index=False)

    print("\nCSV saved successfully")
    print("Output:", output_file)
    print("Objects:", len(final_df))

else:
    print("No clusters found")