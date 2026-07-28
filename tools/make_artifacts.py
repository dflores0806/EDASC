import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def latex_table_bandwidth_by_mode(df: pd.DataFrame) -> str:
    g = df.groupby("mode").agg(
        total_bytes=("bytes_sent", "sum"),
        avg_bytes_s=("bytes_sent", "mean"),
        msgs=("emitted", "sum"),
    ).reset_index()

    order = {"L0": 0, "L1": 1, "L2": 2}
    g["ord"] = g["mode"].map(order).fillna(9)
    g = g.sort_values("ord").drop(columns=["ord"])

    lines = []
    lines.append(r"\begin{table}[!t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Bandwidth usage by operational mode (payload bytes).}")
    lines.append(r"\label{tab:bandwidth_by_mode}")
    lines.append(r"\begin{tabular}{l r r r}")
    lines.append(r"\hline")
    lines.append(r"\textbf{Mode} & \textbf{Total Bytes} & \textbf{Avg. Bytes/s} & \textbf{Msgs Sent} \\")
    lines.append(r"\hline")
    for _, row in g.iterrows():
        lines.append(f"{row['mode']} & {int(row['total_bytes'])} & {row['avg_bytes_s']:.2f} & {int(row['msgs'])} \\\\")
    lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)

import pandas as pd
import matplotlib.pyplot as plt

def plot_incidents_by_minute(df, out_pdf):
    df = df.copy()
    df["minute"] = (df["t_s"] // 60).astype(int)
    pivot = df.pivot_table(index="minute", columns="event", values="seq", aggfunc="count", fill_value=0)

    plt.figure()
    for col in ["NORMAL", "WARNING", "CRITICAL"]:
        if col in pivot.columns:
            plt.plot(pivot.index, pivot[col], label=col)
    plt.xlabel("Minute")
    plt.ylabel("Events / minute")
    plt.title("Incidents by severity over time")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_pdf)
    plt.close()

def plot_l2_bursts(df, out_pdf):
    # bandas donde mode==L2
    df = df.sort_values("t_s")
    in_l2 = (df["mode"] == "L2").values
    t = df["t_s"].values

    spans = []
    start = None
    for i in range(len(in_l2)):
        if in_l2[i] and start is None:
            start = t[i]
        if (not in_l2[i]) and start is not None:
            spans.append((start, t[i]))
            start = None
    if start is not None:
        spans.append((start, t[-1]))

    plt.figure()
    plt.plot(df["t_s"], df["bytes_sent"])
    for a, b in spans:
        plt.axvspan(a, b, alpha=0.2)
    plt.xlabel("Time (s)")
    plt.ylabel("Payload bytes/s")
    plt.title("Bandwidth with L2 burst windows highlighted")
    plt.tight_layout()
    plt.savefig(out_pdf)
    plt.close()

def plot_bytes_boxplot_by_mode(df, out_pdf):
    dd = df[(df["emitted"] == 1) & (df["bytes_sent"] > 0)].copy()
    groups = [dd.loc[dd["mode"] == m, "bytes_sent"].values for m in ["L0", "L1", "L2"] if m in dd["mode"].unique()]

    plt.figure()
    plt.boxplot(groups, labels=[m for m in ["L0", "L1", "L2"] if m in dd["mode"].unique()])
    plt.xlabel("Mode")
    plt.ylabel("Payload bytes (per emitted msg)")
    plt.title("Payload size distribution by mode")
    plt.tight_layout()
    plt.savefig(out_pdf)
    plt.close()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True, help="Path to exported log CSV")
    ap.add_argument("--out", default="paper_out", help="Output folder")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.log)
    
    plot_incidents_by_minute(df, out/"fig_incidents_by_severity.pdf")
    plot_l2_bursts(df, out/"fig_bandwidth_with_bursts.pdf")
    plot_bytes_boxplot_by_mode(df, out/"fig_payload_boxplot_by_mode.pdf")

    # 1) Bandwidth timeline (bytes/s)
    plt.figure()
    plt.plot(df["t_s"], df["bytes_sent"])
    plt.xlabel("Time (s)")
    plt.ylabel("Payload bytes/s")
    plt.title("EDASC bandwidth usage over time (vineyard)")
    plt.tight_layout()
    plt.savefig(out / "fig_bandwidth_timeline.pdf")
    plt.close()

    # 2) Mode timeline
    mapv = {"L0": 0, "L1": 1, "L2": 2}
    y = df["mode"].map(mapv)
    plt.figure()
    plt.step(df["t_s"], y, where="post")
    plt.yticks([0,1,2], ["L0","L1","L2"])
    plt.xlabel("Time (s)")
    plt.ylabel("Mode")
    plt.title("EDASC mode transitions")
    plt.tight_layout()
    plt.savefig(out / "fig_mode_timeline.pdf")
    plt.close()

    # 3) Cloud invocation rate proxy (per minute)
    df["minute"] = (df["t_s"] // 60).astype(int)
    inv = df.groupby("minute")[["anomaly_service","forensic_logger"]].sum().reset_index()

    plt.figure()
    plt.plot(inv["minute"], inv["anomaly_service"], label="anomaly_service")
    plt.plot(inv["minute"], inv["forensic_logger"], label="forensic_logger")
    plt.xlabel("Minute")
    plt.ylabel("Activations / minute")
    plt.title("Cloud-related service activations (proxy)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "fig_cloud_invocations.pdf")
    plt.close()

    # 4) Table LaTeX
    (out / "tab_bandwidth_by_mode.tex").write_text(latex_table_bandwidth_by_mode(df), encoding="utf-8")

    # 5) Basic summary
    transitions = int((df["mode"].shift(1) != df["mode"]).sum() - 1)
    summary = {
        "samples": int(len(df)),
        "sent_msgs": int(df["emitted"].sum()),
        "total_bytes_sent": int(df["bytes_sent"].sum()),
        "mode_counts": df["mode"].value_counts().to_dict(),
        "event_counts": df["event"].value_counts().to_dict() if "event" in df.columns else {},
        "bytes_by_mode": df.groupby("mode")["bytes_sent"].sum().to_dict(),
        "mode_transitions": transitions,
    }
    (out / "summary.json").write_text(pd.Series(summary).to_json(), encoding="utf-8")

    print("Artifacts generated in:", out)

if __name__ == "__main__":
    main()