import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path


THREAD_ENV_NAMES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def parse_child_json(stdout: str):
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            return json.loads(line)
    raise RuntimeError(f"Child process did not return JSON. Output was:\n{stdout}")


def run_config(args, n: int, threads: int, repeat: int):
    compare_script = Path(__file__).with_name("mp_shift_refinement_parallel_compare.py")
    cmd = [
        sys.executable,
        str(compare_script.resolve()),
        "--child",
        "--mode",
        f"threads_{threads}",
        "--n",
        str(n),
        "--density",
        str(args.density),
        "--sigma",
        str(args.sigma),
        "--k",
        str(args.k),
        "--max-iter",
        str(args.max_iter),
        "--tol",
        str(args.tol),
        "--which",
        args.which,
        "--random-state",
        str(args.random_state),
        "--matrix-seed",
        str(args.matrix_seed),
        "--num-threads",
        str(threads),
        "--residual-workers",
        str(threads),
        "--refine-maxit",
        str(args.refine_maxit),
        "--refine-tol",
        str(args.refine_tol),
        "--correction-solve-mode",
        args.correction_solve_mode,
    ]

    env = os.environ.copy()
    for name in THREAD_ENV_NAMES:
        env[name] = str(threads)
    env["MP_LANCZOS_NUM_THREADS"] = str(threads)

    t0 = time.perf_counter()
    completed = subprocess.run(cmd, capture_output=True, text=True, env=env, check=True)
    process_wall = time.perf_counter() - t0

    row = parse_child_json(completed.stdout)
    row["repeat"] = repeat
    row["process_wall"] = process_wall
    return row


def save_csv(rows, path: Path) -> None:
    fieldnames = [
        "repeat",
        "mode",
        "n",
        "density",
        "sigma",
        "k",
        "max_iter",
        "tol",
        "which",
        "random_state",
        "matrix_seed",
        "num_threads",
        "residual_workers",
        "residual_mode",
        "refine_maxit",
        "refine_tol",
        "correction_solve_mode",
        "iterations",
        "max_residual",
        "mean_residual",
        "orthogonality_error",
        "factorization_time",
        "lanczos_loop_time",
        "solve_time",
        "coarse_plu_solve_time",
        "refinement_residual_time",
        "refinement_correction_solve_time",
        "conversion_time",
        "total_refinement_steps",
        "reorth_time",
        "eig_small_time",
        "residual_time",
        "total_time",
        "process_algorithm_wall",
        "process_wall",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})


def mean_time(rows, n: int, threads: int) -> float:
    values = [
        row["total_time"]
        for row in rows
        if int(row["n"]) == n and int(row["num_threads"]) == threads
    ]
    return statistics.mean(values)


def plot_results(rows, matrix_sizes, threads_list, path: Path) -> None:
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 5.2), dpi=160)
    for threads in threads_list:
        y = [mean_time(rows, n, threads) for n in matrix_sizes]
        plt.plot(
            matrix_sizes,
            y,
            marker="o",
            linewidth=2.0,
            markersize=4.5,
            label=f"{threads} threads",
        )

    plt.xlabel("Matrix size n")
    plt.ylabel("Total time (s)")
    plt.title("Total time vs matrix size under different parallel counts")
    plt.xticks(matrix_sizes)
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.legend(title="Parallel count")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def summarize(rows, matrix_sizes, threads_list) -> None:
    print()
    print("=== Size/thread sweep summary: total_time(s) ===")
    header = "n".ljust(8) + "".join(f"{threads:>14} threads" for threads in threads_list)
    print(header)
    for n in matrix_sizes:
        values = "".join(f"{mean_time(rows, n, threads):14.6f}" for threads in threads_list)
        print(f"{n:<8}{values}")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Sweep matrix sizes and thread counts for MP shift-invert iterative refinement."
    )
    parser.add_argument("--matrix-sizes", type=int, nargs="+", default=[2000, 4000, 6000, 8000, 10000])
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--density", type=float, default=0.003)
    parser.add_argument("--sigma", type=float, default=0.013)
    parser.add_argument("--k", type=int, default=6)
    parser.add_argument("--max-iter", type=int, default=200)
    parser.add_argument("--tol", type=float, default=1e-5)
    parser.add_argument("--which", choices=["LM", "SM"], default="LM")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--matrix-seed", type=int, default=123)
    parser.add_argument("--refine-maxit", type=int, default=3)
    parser.add_argument("--refine-tol", type=float, default=1e-10)
    parser.add_argument("--correction-solve-mode", choices=["low", "high"], default="low")
    parser.add_argument("--csv", default="size_thread_sweep_total_time_results.csv")
    parser.add_argument("--figure", default="size_thread_sweep_total_time.png")
    return parser


def main():
    args = build_parser().parse_args()

    print("=== Matrix size and parallel count sweep ===")
    print(f"matrix_sizes={args.matrix_sizes}")
    print(f"threads/residual_workers={args.threads}, repeats={args.repeats}")
    print(
        f"density={args.density}, sigma={args.sigma}, k={args.k}, "
        f"max_iter={args.max_iter}, tol={args.tol}, refine_maxit={args.refine_maxit}"
    )
    print()

    rows = []
    for repeat in range(1, args.repeats + 1):
        for n in args.matrix_sizes:
            for threads in args.threads:
                row = run_config(args, n, threads, repeat)
                rows.append(row)
                print(
                    f"repeat={repeat}, n={n}, threads={threads}: "
                    f"total_time={row['total_time']:.6f}s, "
                    f"iterations={row['iterations']}, "
                    f"max_residual={row['max_residual']:.3e}"
                )

    csv_path = Path(args.csv)
    figure_path = Path(args.figure)
    save_csv(rows, csv_path)
    plot_results(rows, args.matrix_sizes, args.threads, figure_path)
    summarize(rows, args.matrix_sizes, args.threads)
    print()
    print(f"CSV saved to {csv_path.resolve()}")
    print(f"Figure saved to {figure_path.resolve()}")


if __name__ == "__main__":
    main()
