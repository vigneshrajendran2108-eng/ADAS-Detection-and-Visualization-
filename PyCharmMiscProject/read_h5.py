import os
import pandas as pd

folder_path = r"C:\New folder (2)"

# Check folder exists
if not os.path.exists(folder_path):
    print(f"Folder not found: {folder_path}")
    exit()

# Find H5 files
h5_files = [f for f in os.listdir(folder_path) if f.endswith(".h5")]

print(f"Found {len(h5_files)} H5 files")

if len(h5_files) == 0:
    print("No H5 files found in the folder.")
    exit()

# Read files
for file_name in h5_files:

    file_path = os.path.join(folder_path, file_name)

    print("\n" + "=" * 60)
    print(f"File: {file_name}")
    print("=" * 60)

    try:
        with pd.HDFStore(file_path, mode="r") as store:

            keys = store.keys()
            print("Keys:", keys)

            for key in keys:

                print("\n" + "-" * 40)
                print(f"Key: {key}")
                print("-" * 40)

                df = store[key]

                print(f"Shape   : {df.shape}")
                print(f"Columns : {list(df.columns)}")

                print("\nFirst 5 Rows:")
                print(df.head())

    except Exception as e:
        print(f"Error reading {file_name}:")
        print(e)

print("\nFinished reading all H5 files.")