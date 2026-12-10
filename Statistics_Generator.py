import pandas as pd
import os

# ==================================================
# CSV FILE LOCATION
# ==================================================

csv_file = r"C:\Master Thesis\final transfer results\3\CSV\All_Clusters_1p5_to_2p1.csv"

# ==================================================
# CHECK FILE EXISTS
# ==================================================

if not os.path.exists(csv_file):
    print("CSV file not found:")
    print(csv_file)
    exit()

# ==================================================
# LOAD CSV
# ==================================================

df = pd.read_csv(csv_file)

print("\n===================================")
print("KPI STATISTICS REPORT")
print("===================================\n")

# ==================================================
# STORE RESULTS
# ==================================================

summary_rows = []

# ==================================================
# FUNCTION
# ==================================================

def generate_stats(column_name, unit=""):

    if column_name not in df.columns:
        print(f"{column_name} not found\n")
        return

    data = df[column_name].dropna()

    if len(data) == 0:
        print(f"{column_name} contains no data\n")
        return

    mean_val = data.mean()
    median_val = data.median()

    mode_series = data.mode()

    if len(mode_series) > 0:
        mode_val = mode_series.iloc[0]
    else:
        mode_val = float("nan")

    min_val = data.min()
    max_val = data.max()
    std_val = data.std()

    print(f"------ {column_name} ------")
    print(f"Mean                : {mean_val:.3f} {unit}")
    print(f"Median              : {median_val:.3f} {unit}")
    print(f"Mode                : {mode_val:.3f} {unit}")
    print(f"Minimum             : {min_val:.3f} {unit}")
    print(f"Maximum             : {max_val:.3f} {unit}")
    print(f"Standard Deviation  : {std_val:.3f} {unit}")
    print(f"Number of Records   : {len(data)}")
    print()

    summary_rows.append({
        "Parameter": column_name,
        "Mean": round(mean_val, 3),
        "Median": round(median_val, 3),
        "Mode": round(mode_val, 3),
        "Minimum": round(min_val, 3),
        "Maximum": round(max_val, 3),
        "Standard Deviation": round(std_val, 3),
        "Records": len(data),
        "Unit": unit
    })

# ==================================================
# GENERATE STATISTICS
# ==================================================

generate_stats("RangeRad", "m")

generate_stats("VrelRad", "m/s")

generate_stats("AzDeg", "deg")

generate_stats("ElevAng", "rad")

generate_stats("Rcs", "dBsm")

generate_stats("Snr", "dB")

generate_stats("ReceivedSignalStrength", "dBm")

# ==================================================
# SAVE TO EXCEL
# ==================================================

output_excel = os.path.join(
    os.path.dirname(csv_file),
    "KPI_Statistics.xlsx"
)

summary_df = pd.DataFrame(summary_rows)

summary_df.to_excel(
    output_excel,
    index=False
)

print("===================================")
print("EXCEL REPORT GENERATED")
print("===================================")
print(output_excel)