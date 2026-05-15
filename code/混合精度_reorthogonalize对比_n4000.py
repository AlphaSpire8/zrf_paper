import importlib.util
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from experiment_logger import append_experiment_row, save_experiment_table


def load_scan_module():
    """
    Load the existing mixed-precision Lanczos implementation so this script
    reuses exactly the same algorithm code and matrix generator.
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
    """
    Serialize numpy arrays into a compact JSON string for CSV output.
    """
    return json.dumps([float(x) for x in arr], ensure_ascii=False)


def plot_orthogonality_error_comparison(labels, values, save_path: str) -> None:
    plt.figure(figsize=(8, 6))
    plt.bar(labels, values, width=0.55)
    plt.yscale("log")
    plt.ylabel("Orthogonality error")
    plt.title("Orthogonality error comparison")
    plt.grid(True, axis="y")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"图像已保存到: {save_path}")


def plot_series_comparison(
    x_values,
    true_values,
    false_values,
    ylabel: str,
    title: str,
    save_path: str,
    logy: bool = False,
) -> None:
    plt.figure(figsize=(8, 6))
    plt.plot(x_values, true_values, marker="o", linewidth=2, label="reorthogonalize=True")
    plt.plot(x_values, false_values, marker="s", linewidth=2, label="reorthogonalize=False")
    plt.xlabel("Index")
    plt.ylabel(ylabel)
    plt.title(title)
    if logy:
        plt.yscale("log")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"图像已保存到: {save_path}")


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
    reorthogonalize_options = [True, False]
    log_path = "experiment_log_mixed_reorthogonalize.csv"

    print("固定参数：")
    print(f"n = {n}")
    print(f"density = {density}")
    print(f"sigma = {sigma}")
    print(f"k = {k}")
    print(f"tol = {tol}")
    print(f"refine_maxit = {refine_maxit}")
    print("precision = mixed precision (float32 / float64)")
    print(f"比较 reorthogonalize = {reorthogonalize_options}")
    print(f"实验日志将追加保存到: {log_path}")
    print()

    print(f"Generating sparse symmetric matrix: n={n}, density={density} ...")
    A = scan_module.make_test_symmetric_matrix(n=n, density=density, seed=123)
    print("Matrix generated.")
    print("nnz =", A.nnz)
    print()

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

    for reorthogonalize in reorthogonalize_options:
        print("=" * 70)
        print(f"开始实验：reorthogonalize = {reorthogonalize}")

        result = scan_module.algorithm5_plu_shift_invert_lanczos(
            A=A,
            sigma=sigma,
            k=k,
            max_iter=max_iter,
            tol=tol,
            reorthogonalize=reorthogonalize,
            random_state=42,
            num_threads=num_threads,
            residual_workers=residual_workers,
            residual_mode="vectorized",
            which="LM",
            refine_maxit=refine_maxit,
            refine_tol=refine_tol,
            low_dtype=np.float32,
            high_dtype=np.float64,
            verbose=False,
        )

        eigenvalues_sorted = np.sort(np.asarray(result.eigenvalues, dtype=np.float64))
        residuals_sorted = np.sort(np.asarray(result.residual_norms, dtype=np.float64))

        row = {
            "reorthogonalize": bool(reorthogonalize),
            "n": int(n),
            "density": float(density),
            "sigma": float(sigma),
            "k": int(k),
            "tol": float(tol),
            "low_dtype": np.dtype(np.float32).name,
            "high_dtype": np.dtype(np.float64).name,
            "refine_maxit": int(refine_maxit),
            "iterations": int(result.iterations),
            "orthogonality_error": float(result.orthogonality_error),
            "eigenvalues": format_array(eigenvalues_sorted),
            "residual_norms": format_array(residuals_sorted),
            "max_residual": float(np.max(residuals_sorted)),
            "mean_residual": float(np.mean(residuals_sorted)),
            "total_time": float(result.timing.total_time),
        }
        rows.append(row)
        result_map[bool(reorthogonalize)] = {
            "orthogonality_error": float(result.orthogonality_error),
            "eigenvalues": eigenvalues_sorted.copy(),
            "residual_norms": residuals_sorted.copy(),
        }
        append_experiment_row(row, save_path=log_path, fieldnames=fieldnames)

        print(f"orthogonality_error = {row['orthogonality_error']:.6e}")
        print(f"eigenvalues = {row['eigenvalues']}")
        print(f"residual_norms = {row['residual_norms']}")
        print(f"max_residual = {row['max_residual']:.6e}")
        print(f"mean_residual = {row['mean_residual']:.6e}")
        print(f"total_time = {row['total_time']:.6f} s")
        print()

    save_experiment_table(
        rows,
        save_path="mixed_precision_reorthogonalize_comparison_n4000.csv",
        fieldnames=fieldnames,
    )
    print("结果表已保存到: mixed_precision_reorthogonalize_comparison_n4000.csv")

    labels = ["reorth=True", "reorth=False"]
    orth_values = [
        result_map[True]["orthogonality_error"],
        result_map[False]["orthogonality_error"],
    ]
    eigen_idx = np.arange(1, len(result_map[True]["eigenvalues"]) + 1)
    residual_idx = np.arange(1, len(result_map[True]["residual_norms"]) + 1)

    plot_orthogonality_error_comparison(
        labels,
        orth_values,
        save_path="reorthogonalize_orthogonality_error_comparison_n4000.png",
    )
    plot_series_comparison(
        eigen_idx,
        result_map[True]["eigenvalues"],
        result_map[False]["eigenvalues"],
        ylabel="Eigenvalue",
        title="Eigenvalue comparison (mixed precision, n=4000)",
        save_path="reorthogonalize_eigenvalue_comparison_n4000.png",
        logy=False,
    )
    plot_series_comparison(
        residual_idx,
        result_map[True]["residual_norms"],
        result_map[False]["residual_norms"],
        ylabel="Residual norm",
        title="Residual comparison (mixed precision, n=4000)",
        save_path="reorthogonalize_residual_comparison_n4000.png",
        logy=True,
    )


if __name__ == "__main__":
    main()
