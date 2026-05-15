import importlib.util
import sys
from pathlib import Path

import numpy as np

from experiment_logger import append_experiment_row, save_experiment_table


def load_scan_module():
    """
    Reuse the existing mixed-precision Lanczos implementation from the
    matrix-size sweep script.
    """
    module_path = Path(__file__).with_name("MP谱位移迭代精化_矩阵规模扫描.py")
    spec = importlib.util.spec_from_file_location("mp_size_sweep_module", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from: {module_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main():
    scan_module = load_scan_module()

    num_threads = 4
    residual_workers = 4
    scan_module.set_parallel_threads(num_threads)

    n = 4000
    density = 0.003
    tol_values = [1e-8, 1e-7, 1e-6, 1e-5, 1e-4]
    sigma = 0.013
    k = 6
    max_iter = 200
    refine_tol = 1e-10
    refine_maxit = 3
    log_path = "experiment_log_mixed_tol_n4000.csv"
    result_path = "mixed_precision_tol_n4000_results.csv"

    print("Fixed parameters:")
    print(f"n = {n}")
    print(f"density = {density}")
    print(f"tol list = {tol_values}")
    print(f"sigma = {sigma}")
    print(f"k = {k}")
    print("precision = mixed precision (float32 / float64)")
    print(f"refine_maxit = {refine_maxit}")
    print(f"Experiment log will be appended to: {log_path}")
    print()

    print(f"Generating sparse symmetric matrix: n={n}, density={density} ...")
    A = scan_module.make_test_symmetric_matrix(n=n, density=density, seed=123)
    print("Matrix generated.")
    print("nnz =", A.nnz)
    print()

    rows = []

    for tol in tol_values:
        print("=" * 70)
        print(f"Starting experiment: tol = {tol}")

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

        print(f"iterations = {row['iterations']}")
        print(f"max_residual = {row['max_residual']:.6e}")
        print(f"total_time = {row['total_time']:.6f} s")
        print()

    save_experiment_table(rows, save_path=result_path)
    print(f"Result table saved to: {result_path}")


if __name__ == "__main__":
    main()
