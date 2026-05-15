import importlib.util
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker

from experiment_logger import append_experiment_row, save_experiment_table


def load_scan_module():
    """
    Load the existing mixed-precision Lanczos implementation so this script
    reuses the same algorithm code and matrix generator.
    """
    module_path = Path(__file__).with_name("MP谱位移迭代精化_矩阵规模扫描.py")
    spec = importlib.util.spec_from_file_location("mp_size_sweep_module", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from: {module_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def format_array(arr: np.ndarray) -> str:
    return json.dumps([float(x) for x in arr], ensure_ascii=False)


def plot_bar_comparison(
    labels,
    values,
    ylabel: str,
    title: str,
    save_path: str,
    logy: bool = False,
    zoom_if_close: bool = False,
    start_from_zero: bool = False,
) -> None:
    values = np.asarray(values, dtype=float)

    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    bars = ax.bar(labels, values, width=0.55)
    if logy:
        ax.set_yscale("log")
    elif zoom_if_close:
        ymin = float(np.min(values))
        ymax = float(np.max(values))
        spread = ymax - ymin
        lower_pad = max(spread * 0.03, max(abs(ymin), abs(ymax)) * 2e-11)
        upper_pad = max(spread * 0.08, max(abs(ymin), abs(ymax)) * 5e-11)
        ax.set_ylim(ymin - lower_pad, ymax + upper_pad)

        formatter = ticker.ScalarFormatter(useMathText=True)
        formatter.set_scientific(True)
        formatter.set_powerlimits((0, 0))
        formatter.set_useOffset(False)
        ax.yaxis.set_major_formatter(formatter)
        ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=6))
    elif start_from_zero:
        ymax = float(np.max(values))
        ax.set_ylim(0.0, ymax * 1.05 if ymax > 0 else 1.0)

    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, axis="y")

    y0, y1 = ax.get_ylim()
    y_span = y1 - y0
    for bar, value in zip(bars, values):
        x = bar.get_x() + bar.get_width() / 2.0
        y = bar.get_height()
        offset = y_span * 0.012 if y_span != 0 else 0.005
        ax.text(x, y + offset, f"{value:.9e}", ha="center", va="bottom", fontsize=9)

    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"Figure saved to: {save_path}")


def main():
    scan_module = load_scan_module()

    num_threads = 4
    residual_workers = 4
    scan_module.set_parallel_threads(num_threads)

    n = 4000
    density = 0.003
    sigma = 0.013
    k = 6
    max_iter = 200
    tol = 1e-6
    refine_maxit = 3
    refine_tol = 1e-10
    correction_modes = ["low", "high"]
    log_path = "experiment_log_mixed_correction_solve_precision_n4000.csv"

    print("Fixed parameters:")
    print(f"n = {n}")
    print(f"density = {density}")
    print(f"sigma = {sigma}")
    print(f"k = {k}")
    print(f"tol = {tol}")
    print(f"refine_maxit = {refine_maxit}")
    print("coarse solve precision = low precision (float32)")
    print(f"compare correction_solve_mode = {correction_modes}")
    print(f"Experiment log will be appended to: {log_path}")
    print()

    print(f"Generating sparse symmetric matrix: n={n}, density={density} ...")
    A = scan_module.make_test_symmetric_matrix(n=n, density=density, seed=123)
    print("Matrix generated.")
    print("nnz =", A.nnz)
    print()

    rows = []
    result_map = {}
    fieldnames = [
        "correction_solve_mode",
        "n",
        "density",
        "sigma",
        "k",
        "tol",
        "low_dtype",
        "high_dtype",
        "refine_maxit",
        "iterations",
        "eigenvalues",
        "residual_norms",
        "max_residual",
        "mean_residual",
        "orthogonality_error",
        "factorization_time",
        "solve_time",
        "total_time",
    ]

    for correction_solve_mode in correction_modes:
        print("=" * 70)
        print(f"Starting experiment: correction_solve_mode = {correction_solve_mode}")

        result = scan_module.algorithm5_plu_shift_invert_lanczos(
            A=A,
            sigma=sigma,
            k=k,
            max_iter=max_iter,
            tol=tol,
            reorthogonalize=True,
            random_state=42,
            num_threads=num_threads,
            residual_workers=residual_workers,
            residual_mode="vectorized",
            which="LM",
            refine_maxit=refine_maxit,
            refine_tol=refine_tol,
            correction_solve_mode=correction_solve_mode,
            low_dtype=np.float32,
            high_dtype=np.float64,
            verbose=False,
        )

        eigenvalues_sorted = np.sort(np.asarray(result.eigenvalues, dtype=np.float64))
        residuals_sorted = np.sort(np.asarray(result.residual_norms, dtype=np.float64))

        row = {
            "correction_solve_mode": correction_solve_mode,
            "n": int(n),
            "density": float(density),
            "sigma": float(sigma),
            "k": int(k),
            "tol": float(tol),
            "low_dtype": np.dtype(np.float32).name,
            "high_dtype": np.dtype(np.float64).name,
            "refine_maxit": int(refine_maxit),
            "iterations": int(result.iterations),
            "eigenvalues": format_array(eigenvalues_sorted),
            "residual_norms": format_array(residuals_sorted),
            "max_residual": float(np.max(residuals_sorted)),
            "mean_residual": float(np.mean(residuals_sorted)),
            "orthogonality_error": float(result.orthogonality_error),
            "factorization_time": float(result.timing.factorization_time),
            "solve_time": float(result.timing.solve_time),
            "total_time": float(result.timing.total_time),
        }
        rows.append(row)
        result_map[correction_solve_mode] = row
        append_experiment_row(row, save_path=log_path, fieldnames=fieldnames)

        print(f"iterations = {row['iterations']}")
        print(f"max_residual = {row['max_residual']:.6e}")
        print(f"mean_residual = {row['mean_residual']:.6e}")
        print(f"orthogonality_error = {row['orthogonality_error']:.6e}")
        print(f"factorization_time = {row['factorization_time']:.6f} s")
        print(f"solve_time = {row['solve_time']:.6f} s")
        print(f"total_time = {row['total_time']:.6f} s")
        print()

    result_path = "mixed_precision_correction_solve_comparison_n4000.csv"
    save_experiment_table(rows, save_path=result_path, fieldnames=fieldnames)
    print(f"Result table saved to: {result_path}")

    labels = ["correction=low", "correction=high"]
    plot_bar_comparison(
        labels,
        [result_map["low"]["total_time"], result_map["high"]["total_time"]],
        ylabel="Total time (s)",
        title="Correction solve precision vs total time (mixed precision, n=4000)",
        save_path="correction_solve_precision_vs_time_mixed_n4000.png",
        logy=False,
    )
    plot_bar_comparison(
        labels,
        [result_map["low"]["max_residual"], result_map["high"]["max_residual"]],
        ylabel="Maximum residual norm",
        title="Correction solve precision vs maximum residual (mixed precision, n=4000)",
        save_path="correction_solve_precision_vs_residual_mixed_n4000.png",
        logy=False,
        zoom_if_close=False,
        start_from_zero=True,
    )


if __name__ == "__main__":
    main()
