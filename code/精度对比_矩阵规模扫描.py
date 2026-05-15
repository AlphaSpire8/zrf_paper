import importlib.util
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from experiment_logger import DEFAULT_EXPERIMENT_FIELDS, save_experiment_table


def load_scan_module():
    """
    Dynamically load the existing matrix-size sweep script so we can reuse
    the same experiment implementation for both precisions.
    """
    module_path = Path(__file__).with_name("MP谱位移迭代精化_矩阵规模扫描.py")
    spec = importlib.util.spec_from_file_location("mp_size_sweep_module", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from: {module_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def plot_comparison(
    sizes,
    series_list,
    ylabel: str,
    title: str,
    save_path: str,
    show_plot: bool = False,
) -> None:
    """
    Plot multiple precision-result curves on one figure for comparison.
    """
    plt.figure(figsize=(8, 6))
    markers = ["o", "s", "^", "D", "v"]

    for idx, series in enumerate(series_list):
        plt.plot(
            sizes,
            series["values"],
            marker=markers[idx % len(markers)],
            linewidth=2,
            label=series["display_name"],
        )

    plt.xlabel("Matrix size n")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    if show_plot:
        plt.show()
    plt.close()
    print(f"图像已保存到: {save_path}")


def main():
    scan_module = load_scan_module()
    scan_module.set_parallel_threads(4)

    sizes = list(range(1000, 10001, 1000))
    common_kwargs = {
        "sizes": sizes,
        "density": 0.003,
        "sigma": 0.013,
        "k": 6,
        "max_iter": 200,
        "tol": 1e-5,
        "reorthogonalize": True,
        "random_state": 42,
        "matrix_seed": 123,
        "num_threads": 4,
        "residual_workers": 4,
        "residual_mode": "vectorized",
        "which": "LM",
        "refine_maxit": 3,
        "refine_tol": 1e-10,
    }

    precision_configs = [
        {
            "label": "double_precision",
            "display_name": "Double precision",
            "low_dtype": np.float64,
            "high_dtype": np.float64,
            "log_path": "experiment_log_double.csv",
        },
        {
            "label": "mixed_precision",
            "display_name": "Mixed precision",
            "low_dtype": np.float32,
            "high_dtype": np.float64,
            "log_path": "experiment_log_mixed.csv",
        },
    ]

    all_rows = []
    comparison_results = []

    for config in precision_configs:
        print("=" * 70)
        print(f"开始 {config['display_name']} 实验")

        iterations, elapsed_times, max_residuals, rows = scan_module.run_size_sweep_experiment(
            **common_kwargs,
            low_dtype=config["low_dtype"],
            high_dtype=config["high_dtype"],
            log_path=config["log_path"],
        )

        tagged_rows = []
        for row in rows:
            tagged_row = {"precision_label": config["label"], **row}
            tagged_rows.append(tagged_row)
        all_rows.extend(tagged_rows)

        comparison_results.append(
            {
                "label": config["label"],
                "display_name": config["display_name"],
                "iterations": iterations,
                "elapsed_times": elapsed_times,
                "max_residuals": max_residuals,
            }
        )

    save_experiment_table(
        all_rows,
        save_path="precision_comparison_results.csv",
        fieldnames=["precision_label", *DEFAULT_EXPERIMENT_FIELDS],
    )
    print("对比结果表已保存到: precision_comparison_results.csv")

    plot_comparison(
        sizes,
        [
            {"display_name": item["display_name"], "values": item["iterations"]}
            for item in comparison_results
        ],
        ylabel="Convergence iterations",
        title="Matrix size vs convergence iterations",
        save_path="precision_comparison_iterations.png",
        show_plot=False,
    )
    plot_comparison(
        sizes,
        [
            {"display_name": item["display_name"], "values": item["elapsed_times"]}
            for item in comparison_results
        ],
        ylabel="Total time (s)",
        title="Matrix size vs total time",
        save_path="precision_comparison_total_time.png",
        show_plot=False,
    )
    plot_comparison(
        sizes,
        [
            {"display_name": item["display_name"], "values": item["max_residuals"]}
            for item in comparison_results
        ],
        ylabel="Maximum residual norm",
        title="Matrix size vs maximum residual norm",
        save_path="precision_comparison_max_residual.png",
        show_plot=False,
    )


if __name__ == "__main__":
    main()
