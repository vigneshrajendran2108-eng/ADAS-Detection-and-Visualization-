import pandas as pd
from tkinter import Tk
from tkinter.filedialog import askopenfilename

# --------------------------------------------------
# Select CSV File
# --------------------------------------------------

Tk().withdraw()

csv_file = askopenfilename(
    title=r"C:\Master Thesis\final transfer results\3\CSV",
    filetypes=[("CSV Files", "*.csv")]
)

# --------------------------------------------------
# Load Data
# --------------------------------------------------

df = pd.read_csv(csv_file)

print("\n===================================")
print("KPI STATISTICS REPORT")
print("===================================\n")

# --------------------------------------------------
# Function
# --------------------------------------------------

def generate_stats(column_name, unit=""):

    if column_name not in df.columns:
        print(f"{column_name} not found\n")
        return

    data = df[column_name].dropna()

    print(f"------ {column_name} ------")

    print(
        f"Mean               : {data.mean():.3f} {unit}"
    )

    print(
        f"Minimum            : {data.min():.3f} {unit}"
    )

    print(
        f"Maximum            : {data.max():.3f} {unit}"
    )

    print(
        f"Standard Deviation : {data.std():.3f} {unit}"
    )

    print(
        f"Number of Records  : {len(data)}"
    )

    print("\n")


# --------------------------------------------------
# Statistics
# --------------------------------------------------

generate_stats(
    "RangeRad",
    "m"
)

generate_stats(
    "VrelRad",
    "m/s"
)

generate_stats(
    "AzDeg",
    "deg"
)

generate_stats(
    "ElevAng",
    "rad"
)

generate_stats(
    "Rcs",
    "dBsm"
)

generate_stats(
    "Snr",
    "dB"
)

generate_stats(
    "ReceivedSignalStrength",
    "dBm"
)