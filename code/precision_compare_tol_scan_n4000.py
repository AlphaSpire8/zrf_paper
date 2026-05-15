import csv
from pathlib import Path

import matplotlib.pyplot as plt

from experiment_logger import DEFAULT_EXPERIMENT_FIELDS, save_experiment_table


def load_result_rows(csv_path: str):
    with open(csv_path, "r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        row["tol"] = float(row["tol"])
        row["iterations"] = int(row["iterations"])
        row["max_residual"] = float(row["max_residual"])
        row["total_time"] = float(row["total_time"])

    rows.sort(key=lambda row: row["tol"])
    return rows


def plot_tol_comparison(
    tol_values,
    series_list,
    ylabel: str,
    title: str,
    save_path: str,
    log_y: bool = False,
) -> None:
    plt.figure(figsize=(8, 6))
    markers = ["o", "s", "^", "D", "v"]

    for idx, series in enumerate(series_list):
        plt.plot(
            tol_values,
            series["values"],
            marker=markers[idx % len(markers)],
            linewidth=2,
            label=series["display_name"],
        )

    plt.xscale("log")
    if log_y:
        plt.yscale("log")
    plt.xlabel("Tolerance tol")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Figure saved to: {save_path}")


def main():
    mixed_rows = load_result_rows("mixed_precision_tol_n4000_results.csv")
    double_rows = load_result_rows("double_precision_tol_n4000_results.csv")

    tol_values = [row["tol"] for row in mixed_rows]
    if tol_values != [row["tol"] for row in double_rows]:
        raise ValueError("The mixed-precision and double-precision tol grids do not match.")

    all_rows = []
    for label, rows in [
        ("mixed_precision", mixed_rows),
        ("double_precision", double_rows),
    ]:
        for row in rows:
            tagged_row = {"precision_label": label, **row}
            all_rows.append(tagged_row)

    save_experiment_table(
        all_rows,
        save_path="precision_compare_tol_n4000_results.csv",
        fieldnames=["precision_label", *DEFAULT_EXPERIMENT_FIELDS],
    )
    print("Result table saved to: precision_compare_tol_n4000_results.csv")

    plot_tol_comparison(
        tol_values,
        [
            {
                "display_name": "Mixed precision",
                "values": [row["total_time"] for row in mixed_rows],
            },
            {
                "display_name": "Double precision",
                "values": [row["total_time"] for row in double_rows],
            },
        ],
        ylabel="Total time (s)",
        title="Tolerance vs total time (n=4000, density=0.003)",
        save_path="tol_vs_total_time_precision_compare_n4000.png",
        log_y=False,
    )
    plot_tol_comparison(
        tol_values,
        [
            {
                "display_name": "Mixed precision",
                "values": [row["max_residual"] for row in mixed_rows],
            },
            {
                "display_name": "Double precision",
                "values": [row["max_residual"] for row in double_rows],
            },
        ],
        ylabel="Maximum residual norm",
        title="Tolerance vs maximum residual (n=4000, density=0.003)",
        save_path="tol_vs_max_residual_precision_compare_n4000.png",
        log_y=True,
    )


if __name__ == "__main__":
    main()
