import csv
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker

from experiment_logger import DEFAULT_EXPERIMENT_FIELDS, save_experiment_table


K = 3
N = 4000
DENSITY = 0.003
SIGMA = 0.013
MAX_ITER = 200
TOL = 1e-6
RANDOM_STATE = 42
MATRIX_SEED = 123
NUM_THREADS = 4
RESIDUAL_WORKERS = 4
REFINE_TOL = 1e-10
REFINE_MAXIT = 3


def load_algorithm_module():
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


def plot_comparison(sizes, series_list, ylabel, title, save_path, log_x=False, log_y=False):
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
    if log_x:
        plt.xscale("log")
    if log_y:
        plt.yscale("log")
    plt.xlabel(series_list[0].get("xlabel", "Matrix size n"))
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, which="both", linestyle="--" if log_x or log_y else "-", alpha=0.6)
    if len(series_list) > 1:
        plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Figure saved to: {save_path}")


def plot_bar(labels, values, ylabel, title, save_path, logy=False, start_from_zero=False):
    values = np.asarray(values, dtype=float)
    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    bars = ax.bar(labels, values, width=0.55)
    if logy:
        ax.set_yscale("log")
    elif start_from_zero:
        ymax = float(np.max(values))
        ax.set_ylim(0.0, ymax * 1.08 if ymax > 0 else 1.0)

    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.6)

    y0, y1 = ax.get_ylim()
    y_span = y1 - y0
    for bar, value in zip(bars, values):
        x = bar.get_x() + bar.get_width() / 2.0
        y = bar.get_height()
        offset = y_span * 0.012 if y_span != 0 else 0.005
        ax.text(x, y + offset, f"{value:.3e}", ha="center", va="bottom", fontsize=9)

    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"Figure saved to: {save_path}")


def plot_bar_precise(labels, values, ylabel, title, save_path, start_from_zero=False):
    values = np.asarray(values, dtype=float)
    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    bars = ax.bar(labels, values, width=0.55)
    if start_from_zero:
        ymax = float(np.max(values))
        ax.set_ylim(0.0, ymax * 1.08 if ymax > 0 else 1.0)
    else:
        formatter = ticker.ScalarFormatter(useMathText=True)
        formatter.set_scientific(True)
        formatter.set_powerlimits((0, 0))
        formatter.set_useOffset(False)
        ax.yaxis.set_major_formatter(formatter)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.6)

    y0, y1 = ax.get_ylim()
    y_span = y1 - y0
    for bar, value in zip(bars, values):
        x = bar.get_x() + bar.get_width() / 2.0
        y = bar.get_height()
        ax.text(x, y + y_span * 0.012, f"{value:.3e}", ha="center", va="bottom", fontsize=9)
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"Figure saved to: {save_path}")


def run_algorithm(module, A, *, k=K, tol=TOL, low_dtype=np.float32, high_dtype=np.float64,
                  reorthogonalize=True, refine_maxit=REFINE_MAXIT, correction_solve_mode=None,
                  density=DENSITY, n=N):
    kwargs = {
        "A": A,
        "sigma": SIGMA,
        "k": k,
        "max_iter": MAX_ITER,
        "tol": tol,
        "reorthogonalize": reorthogonalize,
        "random_state": RANDOM_STATE,
        "num_threads": NUM_THREADS,
        "residual_workers": RESIDUAL_WORKERS,
        "residual_mode": "vectorized",
        "which": "LM",
        "refine_maxit": refine_maxit,
        "refine_tol": REFINE_TOL,
        "low_dtype": low_dtype,
        "high_dtype": high_dtype,
        "verbose": False,
    }
    if correction_solve_mode is not None:
        kwargs["correction_solve_mode"] = correction_solve_mode

    result = module.algorithm5_plu_shift_invert_lanczos(**kwargs)
    return {
        "n": int(n),
        "density": float(density),
        "sigma": float(SIGMA),
        "k": int(k),
        "tol": float(tol),
        "low_dtype": np.dtype(low_dtype).name,
        "high_dtype": np.dtype(high_dtype).name,
        "refine_maxit": int(refine_maxit),
        "iterations": int(result.iterations),
        "max_residual": float(np.max(result.residual_norms)),
        "mean_residual": float(np.mean(result.residual_norms)),
        "orthogonality_error": float(result.orthogonality_error),
        "factorization_time": float(result.timing.factorization_time),
        "solve_time": float(result.timing.solve_time),
        "reorth_time": float(result.timing.reorth_time),
        "total_time": float(result.timing.total_time),
        "_result": result,
    }


def experiment_precision_size(module):
    sizes = list(range(1000, 10001, 1000))
    common_kwargs = {
        "sizes": sizes,
        "density": DENSITY,
        "sigma": SIGMA,
        "k": K,
        "max_iter": MAX_ITER,
        "tol": 1e-5,
        "reorthogonalize": True,
        "random_state": RANDOM_STATE,
        "matrix_seed": MATRIX_SEED,
        "num_threads": NUM_THREADS,
        "residual_workers": RESIDUAL_WORKERS,
        "residual_mode": "vectorized",
        "which": "LM",
        "refine_maxit": REFINE_MAXIT,
        "refine_tol": REFINE_TOL,
    }
    precision_configs = [
        ("double_precision", "Double precision", np.float64, np.float64),
        ("mixed_precision", "Mixed precision", np.float32, np.float64),
    ]

    rows = []
    results = []
    for label, display_name, low_dtype, high_dtype in precision_configs:
        print(f"Running size scan k=3: {display_name}")
        iterations, elapsed_times, max_residuals, scan_rows = module.run_size_sweep_experiment(
            **common_kwargs,
            low_dtype=low_dtype,
            high_dtype=high_dtype,
            log_path=None,
        )
        rows.extend({"precision_label": label, **row} for row in scan_rows)
        results.append(
            {
                "display_name": display_name,
                "iterations": iterations,
                "elapsed_times": elapsed_times,
                "max_residuals": max_residuals,
            }
        )

    save_experiment_table(
        rows,
        save_path="precision_comparison_results_k3.csv",
        fieldnames=["precision_label", *DEFAULT_EXPERIMENT_FIELDS],
    )
    plot_comparison(
        sizes,
        [{"display_name": item["display_name"], "values": item["iterations"]} for item in results],
        "Convergence iterations",
        "Matrix size vs convergence iterations (k=3)",
        "precision_comparison_iterations_k3.png",
    )
    plot_comparison(
        sizes,
        [{"display_name": item["display_name"], "values": item["elapsed_times"]} for item in results],
        "Total time (s)",
        "Matrix size vs total time (k=3)",
        "precision_comparison_total_time_k3.png",
    )
    plot_comparison(
        sizes,
        [{"display_name": item["display_name"], "values": item["max_residuals"]} for item in results],
        "Maximum residual norm",
        "Matrix size vs maximum residual norm (k=3)",
        "precision_comparison_max_residual_k3.png",
    )


def experiment_reorthogonalize(module):
    print("Running reorthogonalization comparison k=3")
    A = module.make_test_symmetric_matrix(n=N, density=DENSITY, seed=MATRIX_SEED)
    rows = []
    result_map = {}
    fieldnames = [
        "reorthogonalize",
        "n",
        "density",
        "sigma",
        "k",
        "tol",
        "low_dtype",
        "high_dtype",
        "refine_maxit",
        "iterations",
        "orthogonality_error",
        "eigenvalues",
        "residual_norms",
        "max_residual",
        "mean_residual",
        "total_time",
    ]
    for reorth in [True, False]:
        row = run_algorithm(module, A, reorthogonalize=reorth)
        result = row.pop("_result")
        eigenvalues = np.sort(np.asarray(result.eigenvalues, dtype=np.float64))
        residuals = np.sort(np.asarray(result.residual_norms, dtype=np.float64))
        out = {
            "reorthogonalize": bool(reorth),
            **row,
            "eigenvalues": format_array(eigenvalues),
            "residual_norms": format_array(residuals),
        }
        rows.append(out)
        result_map[bool(reorth)] = {
            "orthogonality_error": out["orthogonality_error"],
            "eigenvalues": eigenvalues,
            "residual_norms": residuals,
        }
    save_experiment_table(
        rows,
        save_path="mixed_precision_reorthogonalize_comparison_n4000_k3.csv",
        fieldnames=fieldnames,
    )
    labels = ["reorth=True", "reorth=False"]
    plot_bar(
        labels,
        [result_map[True]["orthogonality_error"], result_map[False]["orthogonality_error"]],
        "Orthogonality error",
        "Orthogonality error comparison (k=3)",
        "reorthogonalize_orthogonality_error_comparison_n4000_k3.png",
        logy=True,
    )
    idx = np.arange(1, len(result_map[True]["eigenvalues"]) + 1)
    plot_comparison(
        idx,
        [
            {"display_name": "reorthogonalize=True", "values": result_map[True]["eigenvalues"]},
            {"display_name": "reorthogonalize=False", "values": result_map[False]["eigenvalues"]},
        ],
        "Eigenvalue",
        "Eigenvalue comparison (mixed precision, n=4000, k=3)",
        "reorthogonalize_eigenvalue_comparison_n4000_k3.png",
    )
    plot_comparison(
        idx,
        [
            {"display_name": "reorthogonalize=True", "values": result_map[True]["residual_norms"]},
            {"display_name": "reorthogonalize=False", "values": result_map[False]["residual_norms"]},
        ],
        "Residual norm",
        "Residual comparison (mixed precision, n=4000, k=3)",
        "reorthogonalize_residual_comparison_n4000_k3.png",
        log_y=True,
    )


def experiment_refine_maxit(module):
    print("Running refine_maxit scan k=3")
    A = module.make_test_symmetric_matrix(n=N, density=DENSITY, seed=MATRIX_SEED)
    values = [0, 1, 2, 3, 4, 5]
    rows = []
    total_times = []
    max_residuals = []
    for refine_maxit in values:
        row = run_algorithm(module, A, refine_maxit=refine_maxit)
        row.pop("_result")
        rows.append(row)
        total_times.append(row["total_time"])
        max_residuals.append(row["max_residual"])
    save_experiment_table(rows, save_path="mixed_precision_refine_maxit_n4000_results_k3.csv")
    plot_comparison(
        values,
        [{"display_name": "Mixed precision", "values": total_times, "xlabel": "refine_maxit"}],
        "Total time (s)",
        "refine_maxit vs total time (mixed precision, n=4000, k=3)",
        "refine_maxit_vs_time_mixed_n4000_k3.png",
    )
    plot_comparison(
        values,
        [{"display_name": "Mixed precision", "values": max_residuals, "xlabel": "refine_maxit"}],
        "Maximum residual norm",
        "refine_maxit vs maximum residual (mixed precision, n=4000, k=3)",
        "refine_maxit_vs_residual_mixed_n4000_k3.png",
        log_y=True,
    )


def experiment_density(module):
    print("Running density scan k=3")
    densities = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
    rows = []
    total_times = []
    max_residuals = []
    for density in densities:
        A = module.make_test_symmetric_matrix(n=N, density=density, seed=MATRIX_SEED)
        row = run_algorithm(module, A, density=density)
        row.pop("_result")
        rows.append(row)
        total_times.append(row["total_time"])
        max_residuals.append(row["max_residual"])
    save_experiment_table(rows, save_path="mixed_precision_density_n4000_results_k3.csv")
    plot_comparison(
        densities,
        [{"display_name": "Mixed precision", "values": total_times, "xlabel": "Density"}],
        "Total time (s)",
        "Density vs total time (mixed precision, n=4000, k=3)",
        "density_vs_total_time_mixed_n4000_k3.png",
        log_x=True,
    )
    plot_comparison(
        densities,
        [{"display_name": "Mixed precision", "values": max_residuals, "xlabel": "Density"}],
        "Maximum residual norm",
        "Density vs maximum residual (mixed precision, n=4000, k=3)",
        "density_vs_max_residual_mixed_n4000_k3.png",
        log_x=True,
        log_y=True,
    )


def experiment_correction_solve(module):
    print("Running correction solve precision comparison k=3")
    A = module.make_test_symmetric_matrix(n=N, density=DENSITY, seed=MATRIX_SEED)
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
    for mode in ["low", "high"]:
        row = run_algorithm(module, A, correction_solve_mode=mode)
        result = row.pop("_result")
        eigenvalues = np.sort(np.asarray(result.eigenvalues, dtype=np.float64))
        residuals = np.sort(np.asarray(result.residual_norms, dtype=np.float64))
        out = {
            "correction_solve_mode": mode,
            **row,
            "eigenvalues": format_array(eigenvalues),
            "residual_norms": format_array(residuals),
        }
        rows.append(out)
        result_map[mode] = out
    save_experiment_table(
        rows,
        save_path="mixed_precision_correction_solve_comparison_n4000_k3.csv",
        fieldnames=fieldnames,
    )
    labels = ["correction=low", "correction=high"]
    plot_bar_precise(
        labels,
        [result_map["low"]["total_time"], result_map["high"]["total_time"]],
        "Total time (s)",
        "Correction solve precision vs total time (mixed precision, n=4000, k=3)",
        "correction_solve_precision_vs_time_mixed_n4000_k3.png",
    )
    plot_bar_precise(
        labels,
        [result_map["low"]["max_residual"], result_map["high"]["max_residual"]],
        "Maximum residual norm",
        "Correction solve precision vs maximum residual (mixed precision, n=4000, k=3)",
        "correction_solve_precision_vs_residual_mixed_n4000_k3.png",
        start_from_zero=True,
    )


def experiment_tol(module):
    print("Running tolerance scan k=3")
    tol_values = [1e-8, 1e-7, 1e-6, 1e-5, 1e-4]
    A = module.make_test_symmetric_matrix(n=N, density=DENSITY, seed=MATRIX_SEED)
    precision_configs = [
        ("mixed_precision", "Mixed precision", np.float32, np.float64),
        ("double_precision", "Double precision", np.float64, np.float64),
    ]
    all_rows = []
    by_precision = {}
    for label, display_name, low_dtype, high_dtype in precision_configs:
        rows = []
        for tol in tol_values:
            row = run_algorithm(module, A, tol=tol, low_dtype=low_dtype, high_dtype=high_dtype)
            row.pop("_result")
            rows.append(row)
            all_rows.append({"precision_label": label, **row})
        by_precision[label] = {"display_name": display_name, "rows": rows}
        save_experiment_table(rows, save_path=f"{label}_tol_n4000_results_k3.csv")

    save_experiment_table(
        all_rows,
        save_path="precision_compare_tol_n4000_results_k3.csv",
        fieldnames=["precision_label", *DEFAULT_EXPERIMENT_FIELDS],
    )
    plot_comparison(
        tol_values,
        [
            {
                "display_name": item["display_name"],
                "values": [row["total_time"] for row in item["rows"]],
                "xlabel": "Tolerance tol",
            }
            for item in by_precision.values()
        ],
        "Total time (s)",
        "Tolerance vs total time (n=4000, density=0.003, k=3)",
        "tol_vs_total_time_precision_compare_n4000_k3.png",
        log_x=True,
    )
    plot_comparison(
        tol_values,
        [
            {
                "display_name": item["display_name"],
                "values": [row["max_residual"] for row in item["rows"]],
                "xlabel": "Tolerance tol",
            }
            for item in by_precision.values()
        ],
        "Maximum residual norm",
        "Tolerance vs maximum residual (n=4000, density=0.003, k=3)",
        "tol_vs_max_residual_precision_compare_n4000_k3.png",
        log_x=True,
        log_y=True,
    )


def main():
    module = load_algorithm_module()
    module.set_parallel_threads(NUM_THREADS)
    print("Starting all k=3 experiments.")
    experiment_precision_size(module)
    experiment_reorthogonalize(module)
    experiment_refine_maxit(module)
    experiment_density(module)
    experiment_correction_solve(module)
    experiment_tol(module)
    print("All k=3 experiments finished.")


if __name__ == "__main__":
    main()
