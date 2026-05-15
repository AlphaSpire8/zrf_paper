import importlib.util
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from experiment_logger import append_experiment_row, save_experiment_table


def load_scan_module():
    """
    Load the existing mixed-precision Lanczos implementation from the
    matrix-size sweep script so we can reuse the same algorithm code.
    """
    module_path = Path(__file__).with_name("MP谱位移迭代精化_矩阵规模扫描.py")
    spec = importlib.util.spec_from_file_location("mp_size_sweep_module", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from: {module_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def plot_refine_maxit_curve(
    refine_maxit_values,
    values,
    ylabel: str,
    title: str,
    save_path: str,
    show_plot: bool = False,
) -> None:
    plt.figure(figsize=(8, 6))
    plt.plot(refine_maxit_values, values, marker="o", linewidth=2)
    plt.xlabel("refine_maxit")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    if show_plot:
        plt.show()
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
    refine_tol = 1e-10
    refine_maxit_values = [0, 1, 2, 3, 4, 5]
    log_path = "experiment_log_mixed_refine_maxit.csv"

    print("固定参数：")
    print(f"n = {n}")
    print(f"density = {density}")
    print(f"sigma = {sigma}")
    print(f"k = {k}")
    print(f"tol = {tol}")
    print("precision = mixed precision (float32 / float64)")
    print(f"扫描 refine_maxit = {refine_maxit_values}")
    print(f"实验日志将追加保存到: {log_path}")
    print()

    print(f"Generating sparse symmetric matrix: n={n}, density={density} ...")
    A = scan_module.make_test_symmetric_matrix(n=n, density=density, seed=123)
    print("Matrix generated.")
    print("nnz =", A.nnz)
    print()

    rows = []
    total_times = []
    max_residuals = []

    for refine_maxit in refine_maxit_values:
        print("=" * 70)
        print(f"开始实验：refine_maxit = {refine_maxit}")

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
            low_dtype=np.float32,
            high_dtype=np.float64,
            verbose=False,
        )

        row = {
            "n": int(n),
            "density": float(density),
            "sigma": float(sigma),
            "k": int(k),
            "tol": float(tol),
            "low_dtype": np.dtype(np.float32).name,
            "high_dtype": np.dtype(np.float64).name,
            "refine_maxit": int(refine_maxit),
            "iterations": int(result.iterations),
            "max_residual": float(np.max(result.residual_norms)),
            "mean_residual": float(np.mean(result.residual_norms)),
            "orthogonality_error": float(result.orthogonality_error),
            "factorization_time": float(result.timing.factorization_time),
            "solve_time": float(result.timing.solve_time),
            "reorth_time": float(result.timing.reorth_time),
            "total_time": float(result.timing.total_time),
        }
        rows.append(row)
        append_experiment_row(row, save_path=log_path)

        total_times.append(row["total_time"])
        max_residuals.append(row["max_residual"])

        print(f"iterations = {row['iterations']}")
        print(f"max_residual = {row['max_residual']:.6e}")
        print(f"total_time = {row['total_time']:.6f} s")
        print()

    save_experiment_table(
        rows,
        save_path="mixed_precision_refine_maxit_n4000_results.csv",
    )
    print("结果表已保存到: mixed_precision_refine_maxit_n4000_results.csv")

    plot_refine_maxit_curve(
        refine_maxit_values,
        max_residuals,
        ylabel="Maximum residual norm",
        title="refine_maxit vs maximum residual (mixed precision, n=4000)",
        save_path="refine_maxit_vs_residual_mixed_n4000.png",
        show_plot=False,
    )
    plot_refine_maxit_curve(
        refine_maxit_values,
        total_times,
        ylabel="Total time (s)",
        title="refine_maxit vs total time (mixed precision, n=4000)",
        save_path="refine_maxit_vs_time_mixed_n4000.png",
        show_plot=False,
    )


if __name__ == "__main__":
    main()
