"""SRR630 Radar Measurement Framework (desktop app)

Install:  pip install pandas numpy matplotlib scikit-learn scipy
Run:      python radar_app.py
"""
import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import matplotlib
import matplotlib.style
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from scipy.spatial import ConvexHull
from sklearn.cluster import DBSCAN

REQUIRED = ["RangeRad", "AzAng"]
OPTIONAL = ["ElevAng", "VrelRad", "Rcs", "Snr", "ReceivedSignalStrength"]


# Instrument-cluster palette; Bahnschrift is the DIN-style font shipped with Windows
BG, PANEL, LINE = "#14181D", "#1E252D", "#333D48"
TEXT, MUTED, ACCENT = "#E6EBF0", "#8C9AA8", "#35C4F0"
FONT = "Bahnschrift"
DARK = {
    "figure.facecolor": PANEL, "axes.facecolor": PANEL, "axes.edgecolor": LINE,
    "axes.labelcolor": TEXT, "text.color": TEXT, "xtick.color": MUTED,
    "ytick.color": MUTED, "grid.color": LINE, "legend.facecolor": PANEL,
    "axes.prop_cycle": matplotlib.cycler(color=[ACCENT, "#FFB547", "#7EE0A1"]),
}


# ---------------- DATA ----------------
def load_csv(path, rmin, rmax):
    d = pd.read_csv(path, sep=None, engine="python")  # detects , or ;
    missing = [c for c in REQUIRED if c not in d.columns]
    if missing:
        raise ValueError(f"CSV is missing columns {missing}")
    if "Timestamp" not in d.columns:
        d["Timestamp"] = np.arange(len(d))  # row order is used as time
    if "SourceFile" not in d.columns:
        d["SourceFile"] = os.path.basename(path)
    d = d.reindex(columns=REQUIRED + OPTIONAL + ["Timestamp", "SourceFile"])
    for col in REQUIRED + OPTIONAL + ["Timestamp"]:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d["AzDeg"] = np.degrees(d["AzAng"])  # AzAng must be in radians
    d = d[d["RangeRad"].between(rmin, rmax) & d["AzDeg"].between(-90, 90)].copy()
    if d.empty:
        raise ValueError("No detections in the selected range.")
    d["DistX"] = d["RangeRad"] * np.cos(d["AzAng"])
    d["DistY"] = d["RangeRad"] * np.sin(d["AzAng"])
    df = d.sort_values("Timestamp")
    df["Timestamp_rel"] = df["Timestamp"] - df["Timestamp"].min()
    return df


def statistics(df):
    rows = {}
    for label, col in [("Range (m)", "RangeRad"), ("Velocity", "VrelRad"),
                       ("RCS (dBsm)", "Rcs"), ("SNR (dB)", "Snr")]:
        s = df[col].dropna()
        if s.empty:
            continue
        # Mode of values rounded to 2 decimals (raw floats rarely repeat)
        rows[label] = [s.mean(), s.median(), s.round(2).mode().iloc[0],
                       s.std(), s.min(), s.max(), len(s)]
    return pd.DataFrame.from_dict(
        rows, orient="index",
        columns=["Mean", "Median", "Mode", "Std", "Min", "Max", "Count"])


# ---------------- PLOTS ----------------
def new_axes(title, xlabel, ylabel):
    fig = Figure(figsize=(12, 7), layout="constrained")
    ax = fig.add_subplot()
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(True, alpha=0.4)
    return fig, ax


def xy_plot(df, x, y, title, xlabel, ylabel, line=False):
    fig, ax = new_axes(title, xlabel, ylabel)
    if line:
        ax.plot(df[x], df[y])
    else:
        ax.scatter(df[x], df[y], s=12, alpha=0.6)
    return fig


def trajectory(df):
    fig, ax = new_axes("Target Trajectory Colored by RCS",
                       "Y Position (m)", "X Position (m)")
    sc = ax.scatter(df["DistY"], df["DistX"], c=df["Rcs"], s=30)
    fig.colorbar(sc, ax=ax, label="RCS (dBsm)")
    return fig


def bubble(df):
    fig, ax = new_axes("Calculated Detection Range vs Azimuth",
                       "Azimuth Angle (deg)", "Range (m)")
    sig = df["ReceivedSignalStrength"]
    span = sig.max() - sig.min()
    size = (sig - sig.min()) / (span if span else 1) * 50 + 10
    sc = ax.scatter(df["AzDeg"], np.hypot(df["DistX"], df["DistY"]), s=size,
                    c=sig, alpha=0.7, edgecolors="black", linewidths=0.3)
    fig.colorbar(sc, ax=ax, label="Received Signal Strength (dBm)")
    return fig


def boxplot(df):
    fig, ax = new_axes("Detection Range Distribution", "", "Range (m)")
    ax.boxplot(df["RangeRad"].dropna(), patch_artist=True)
    return fig


def clusters(df, eps, min_samples, rmax):
    fig, ax = new_axes("SRR630 Cluster Aggregation Using DBSCAN + Convex Hull",
                       "Lateral Position Y (m)", "Longitudinal Position X (m)")
    d = df.dropna(subset=["DistX", "DistY"]).copy()
    d["ClusterID"] = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(
        d[["DistY", "DistX"]].values)
    ax.scatter(0, 0, marker="^", s=220, color="red", label="SRR630 Sensor", zorder=50)
    number = 0
    for cid, c in d.groupby("ClusterID"):
        if cid == -1 or len(c) < 4:
            continue
        number += 1
        xy = c[["DistY", "DistX"]].values
        ax.scatter(xy[:, 0], xy[:, 1], s=8, color="C0")
        try:
            hull = xy[ConvexHull(xy).vertices]
            ax.fill(hull[:, 0], hull[:, 1], color="C0", alpha=0.18)
        except Exception:
            pass  # points on one line have no polygon
        cx, cy = xy.mean(axis=0)
        ax.scatter(cx, cy, marker="X", s=120, color=matplotlib.rcParams["text.color"], zorder=100)
        ax.annotate(f"Obj-{number}\nPts={len(c)}\nR={c['RangeRad'].mean():.2f}\n"
                    f"RCS={c['Rcs'].mean():.1f}", (cx, cy), xytext=(15, 10),
                    textcoords="offset points", fontsize=7,
                    bbox=dict(facecolor=matplotlib.rcParams["axes.facecolor"],
                              edgecolor=matplotlib.rcParams["axes.edgecolor"], alpha=0.9))
    ax.plot([-1, 1, 1, -1, -1], [-4.5, -4.5, 0, 0, -4.5], color=matplotlib.rcParams["text.color"])  # vehicle
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlim(-5, 5)
    ax.set_ylim(-4.7, max(rmax, 2.1))
    ax.legend(loc="upper right")
    noise = int((d["ClusterID"] == -1).sum())
    ax.set_title(f"{ax.get_title()}  |  Objects: {number}, Noise points: {noise}")
    return fig


def kpi_data(df):
    g = df.groupby((df["AzDeg"] / 2).round() * 2)
    count = g.size() / g.size().max() * 100
    # name: (values, spread, y label)
    return {
        "01_DetectionRate_vs_Angle": (count, None, "Relative detection count (%)"),
        "02_RCS_vs_Angle": (g["Rcs"].mean(), None, "RCS (dBsm)"),
        "03_Range_vs_Angle": (g["RangeRad"].mean(), None, "Range (m)"),
        "04_Velocity_vs_Angle": (g["VrelRad"].mean(), None, "Relative velocity"),
        "05_Azimuth_Spread": (g["AzDeg"].mean(), g["AzDeg"].std(), "Measured azimuth (deg)"),
        "06_Elevation_Performance": (g["ElevAng"].mean(), g["ElevAng"].std(), "Elevation (rad)"),
    }


def draw_kpi(ax, name, data):
    values, spread, ylabel = data
    ax.errorbar(values.index, values.values,
                yerr=None if spread is None else spread.fillna(0).values,
                fmt="o-", capsize=3)
    if name.startswith("04"):
        ax.axhline(0, color="red")
    if name.startswith("05"):
        ax.plot(values.index, values.index, "r--", label="Bin centre")
        ax.legend()
    ax.set(title=name[3:].replace("_", " "), xlabel="Azimuth bin (deg)", ylabel=ylabel)
    ax.grid(True)


def stats_figure(stats):
    fig = Figure(figsize=(12, 4), layout="constrained")
    ax = fig.add_subplot()
    ax.axis("off")
    ax.set_title("Measurement Statistics")
    if not stats.empty:
        cells = [[f"{v:.0f}" if c == "Count" else f"{v:.3f}" for c, v in row.items()]
                 for _, row in stats.iterrows()]
        table = ax.table(cellText=cells, rowLabels=list(stats.index),
                         colLabels=list(stats.columns), loc="center")
        table.scale(1, 2)
        for cell in table.get_celld().values():
            cell.set_facecolor(matplotlib.rcParams["axes.facecolor"])
            cell.set_edgecolor(matplotlib.rcParams["axes.edgecolor"])
            cell.get_text().set_color(matplotlib.rcParams["text.color"])
    return fig


def build_figures(df, eps, min_samples, rmax):
    figs = {
        "Statistics": stats_figure(statistics(df)),
        "Target_Trajectory_RCS": trajectory(df),
        "Cluster_Object_Polygons": clusters(df, eps, min_samples, rmax),
        "RCS_vs_Time": xy_plot(df, "Timestamp_rel", "Rcs", "RCS vs Time", "Time", "RCS", True),
        "Signal_vs_Azimuth": xy_plot(df, "AzDeg", "ReceivedSignalStrength",
                                     "Signal Strength vs Azimuth", "Azimuth (deg)", "Signal Strength"),
        "X_Position_vs_Azimuth": xy_plot(df, "AzDeg", "DistX", "X Position vs Azimuth",
                                         "Azimuth (deg)", "X Position (m)"),
        "Y_Position_vs_Azimuth": xy_plot(df, "AzDeg", "DistY", "Y Position vs Azimuth",
                                         "Azimuth (deg)", "Y Position (m)"),
        "Azimuth_vs_Time": xy_plot(df, "Timestamp_rel", "AzDeg", "Azimuth Angle vs Time",
                                   "Relative Time", "Azimuth (deg)", True),
        "Calculated_Range_vs_Azimuth_Bubble": bubble(df),
        "Detection_Range_Distribution": boxplot(df),
    }
    kpis = kpi_data(df)
    for name, data in kpis.items():
        figs[name] = Figure(figsize=(12, 6), layout="constrained")
        draw_kpi(figs[name].add_subplot(), name, data)
    dash = Figure(figsize=(18, 10), layout="constrained")
    for ax, (name, data) in zip(dash.subplots(2, 3).flat, kpis.items()):
        draw_kpi(ax, name, data)
    dash.suptitle("Radar Performance KPI Dashboard", fontsize=16)
    figs["07_KPI_Dashboard"] = dash
    return figs


# ---------------- APP ----------------
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        matplotlib.rcParams.update(DARK)
        self.title("SRR630 Radar Measurement Framework")
        self.geometry("1400x850")
        self.configure(bg=BG)
        self.path, self.figs, self.df, self.canvas = None, {}, None, None

        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure(".", background=BG, foreground=TEXT, font=(FONT, 11))
        style.configure("Muted.TLabel", foreground=MUTED)
        style.configure("TEntry", fieldbackground=PANEL, foreground=TEXT,
                        insertcolor=TEXT, bordercolor=LINE, lightcolor=LINE, padding=5)
        style.configure("TButton", background=PANEL, bordercolor=LINE,
                        lightcolor=PANEL, darkcolor=PANEL, padding=9)
        style.map("TButton", background=[("active", LINE)])
        style.configure("Run.TButton", background=ACCENT, foreground=BG,
                        lightcolor=ACCENT, darkcolor=ACCENT, font=(FONT, 12, "bold"))
        style.map("Run.TButton", background=[("active", TEXT)])

        self.header()
        left = ttk.Frame(self, padding=16)
        left.pack(side="left", fill="y")
        ttk.Button(left, text="Select CSV file", command=self.select).pack(fill="x")
        self.info = ttk.Label(left, text="No file selected", style="Muted.TLabel",
                              wraplength=250)
        self.info.pack(anchor="w", pady=(6, 12))
        self.entries = {}
        for label, default in [("Min range (m)", 1.5), ("Max range (m)", 2.1),
                               ("DBSCAN eps (m)", 0.7), ("DBSCAN min samples", 8)]:
            ttk.Label(left, text=label, style="Muted.TLabel").pack(anchor="w")
            self.entries[label] = ttk.Entry(left, font=(FONT, 11))
            self.entries[label].insert(0, str(default))
            self.entries[label].pack(fill="x", pady=(0, 6))
        ttk.Button(left, text="Run analysis", style="Run.TButton",
                   command=self.run).pack(fill="x", pady=(8, 6))
        ttk.Button(left, text="Export results", command=self.export).pack(fill="x")
        self.listbox = tk.Listbox(
            left, width=34, exportselection=False, bg=BG, fg=TEXT, font=(FONT, 11),
            selectbackground=PANEL, selectforeground=ACCENT, activestyle="none",
            borderwidth=0, highlightthickness=0)
        self.listbox.pack(fill="both", expand=True, pady=(14, 0))
        self.listbox.bind("<<ListboxSelect>>", self.show)

        main = tk.Frame(self, bg=BG)
        main.pack(side="right", fill="both", expand=True, padx=(0, 16), pady=16)
        cards = tk.Frame(main, bg=BG)
        cards.pack(fill="x", pady=(0, 12))
        self.readouts = {}
        for i, name in enumerate(["Detections", "Mean range (m)",
                                  "Mean RCS (dBsm)", "Mean SNR (dB)"]):
            card = tk.Frame(cards, bg=PANEL, padx=16, pady=8)
            card.grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else 10, 0))
            cards.columnconfigure(i, weight=1, uniform="card")
            self.readouts[name] = tk.Label(card, text="--", bg=PANEL, fg=TEXT,
                                           font=(FONT, 26))
            self.readouts[name].pack(anchor="w")
            tk.Label(card, text=name, bg=PANEL, fg=MUTED, font=(FONT, 10)).pack(anchor="w")
        self.view = tk.Frame(main, bg=PANEL)
        self.view.pack(fill="both", expand=True)
        tk.Label(self.view, text="Select a CSV file, then run the analysis.",
                 bg=PANEL, fg=MUTED, font=(FONT, 14)).pack(expand=True)

    def header(self):
        bar = tk.Canvas(self, height=84, bg=PANEL, highlightthickness=0)
        bar.pack(side="top", fill="x")
        bar.create_text(20, 30, anchor="w", text="Automotive radar measurement",
                        fill=TEXT, font=(FONT, 22))
        bar.create_text(20, 62, anchor="w", text="SRR630 analysis framework",
                        fill=MUTED, font=(FONT, 11))

        def sweep(event):  # radar range rings, redrawn when the window resizes
            bar.delete("radar")
            x, y = event.width - 150, 92
            for r in (30, 55, 80):
                bar.create_arc(x - r, y - r, x + r, y + r, start=30, extent=120,
                               style="arc", outline=ACCENT, tags="radar")
            for dx in (-69, 0, 69):
                bar.create_line(x, y, x + dx, y - (80 if dx == 0 else 40),
                                fill=LINE, tags="radar")
            bar.create_line(0, 82, event.width, 82, fill=ACCENT, width=3, tags="radar")

        bar.bind("<Configure>", sweep)

    def select(self):
        path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
        if path:
            self.path = path
            self.info.config(text=os.path.basename(path))

    def run(self):
        if not self.path:
            messagebox.showinfo("Radar app", "Please select a CSV file first.")
            return
        self.config(cursor="watch")
        self.update()
        try:
            rmin, rmax, eps, samples = (float(e.get()) for e in self.entries.values())
            df = load_csv(self.path, rmin, rmax)
            self.figs = build_figures(df, eps, int(samples), rmax)
            self.df, self.settings = df, (eps, int(samples), rmax)
            values = [str(len(df))] + [
                "--" if df[c].isna().all() else f"{df[c].mean():.2f}"
                for c in ("RangeRad", "Rcs", "Snr")]
            for label, value in zip(self.readouts.values(), values):
                label.config(text=value)
            self.listbox.delete(0, "end")
            for name in self.figs:
                self.listbox.insert("end", "  " + name.lstrip("0123456789_").replace("_", " "))
            self.listbox.selection_set(0)
            self.show()
            self.info.config(text=f"{os.path.basename(self.path)}: {len(df)} detections")
        except Exception as e:
            messagebox.showerror("Analysis failed", str(e))
        finally:
            self.config(cursor="")

    def show(self, _event=None):
        if not self.listbox.curselection():
            return
        for widget in self.view.winfo_children():
            widget.destroy()
        fig = list(self.figs.values())[self.listbox.curselection()[0]]
        self.canvas = FigureCanvasTkAgg(fig, master=self.view)
        NavigationToolbar2Tk(self.canvas, self.view)  # zoom, pan, save
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.draw()

    def export(self):
        if self.df is None:
            messagebox.showinfo("Radar app", "Run the analysis first.")
            return
        folder = filedialog.askdirectory(title="Choose output folder")
        if not folder:
            return
        try:
            out = os.path.join(folder, "Results")
            os.makedirs(out, exist_ok=True)
            self.df.to_csv(os.path.join(out, "Filtered_Clusters.csv"), index=False)
            statistics(self.df).to_csv(os.path.join(out, "Statistics.csv"))
            # Rebuild on white so the PNGs suit a printed thesis
            with matplotlib.style.context("default"):
                for name, fig in build_figures(self.df, *self.settings).items():
                    fig.savefig(os.path.join(out, name + ".png"), dpi=300)
            messagebox.showinfo("Export complete", out)
        except Exception as e:
            messagebox.showerror("Export failed", str(e))


if __name__ == "__main__":
    try:  # sharp text on high-resolution Windows screens
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    App().mainloop()
