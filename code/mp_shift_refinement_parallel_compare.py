import argparse
import csv
import inspect
import json
import os
import statistics
import subprocess
import sys
import time
import types
from pathlib import Path


THREAD_ENV_NAMES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def configure_thread_env(num_threads: int) -> None:
    value = str(num_threads)
    os.environ["MP_LANCZOS_NUM_THREADS"] = value
    for name in THREAD_ENV_NAMES:
        os.environ[name] = value


def load_algorithm_module(num_threads: int):
    """Load MP谱位移迭代精化.py after forcing the early thread setting."""
    configure_thread_env(num_threads)

    source_path = Path(__file__).with_name("MP谱位移迭代精化.py")
    source = source_path.read_text(encoding="utf-8")
    source = source.replace(
        "DEFAULT_NUM_THREADS = 4",
        'DEFAULT_NUM_THREADS = int(os.environ.get("MP_LANCZOS_NUM_THREADS", "4"))',
        1,
    )

    module = types.ModuleType("mp_shift_refinement_impl")
    module.__file__ = str(source_path)
    module.__name__ = "mp_shift_refinement_impl"
    exec(compile(source, str(source_path), "exec"), module.__dict__)
    return module


def run_child(args) -> None:
    module = load_algorithm_module(args.num_threads)
    np = module.np

    A = module.make_test_symmetric_matrix(
        n=args.n,
        density=args.density,
        seed=args.matrix_seed,
    )

    t0 = time.perf_counter()
    run_kwargs = {
        "A": A,
        "sigma": args.sigma,
        "k": args.k,
        "max_iter": args.max_iter,
        "tol": args.tol,
        "reorthogonalize": True,
        "random_state": args.random_state,
        "num_threads": args.num_threads,
        "residual_workers": args.residual_workers,
        "residual_mode": "parallel",
        "which": args.which,
        "refine_maxit": args.refine_maxit,
        "refine_tol": args.refine_tol,
        "correction_solve_mode": args.correction_solve_mode,
        "low_dtype": np.float32,
        "high_dtype": np.float64,
        "verbose": False,
    }
    valid_params = inspect.signature(module.algorithm5_plu_shift_invert_lanczos).parameters
    run_kwargs = {name: value for name, value in run_kwargs.items() if name in valid_params}
    result = module.algorithm5_plu_shift_invert_lanczos(**run_kwargs)
    process_algorithm_wall = time.perf_counter() - t0

    timing = result.timing
    payload = {
        "mode": args.mode,
        "n": args.n,
        "density": args.density,
        "sigma": args.sigma,
        "k": args.k,
        "max_iter": args.max_iter,
        "tol": args.tol,
        "which": args.which,
        "random_state": args.random_state,
        "matrix_seed": args.matrix_seed,
        "num_threads": args.num_threads,
        "residual_workers": args.residual_workers,
        "residual_mode": "parallel",
        "refine_maxit": args.refine_maxit,
        "refine_tol": args.refine_tol,
        "correction_solve_mode": args.correction_solve_mode,
        "iterations": int(result.iterations),
        "max_residual": float(np.max(result.residual_norms)),
        "mean_residual": float(np.mean(result.residual_norms)),
        "orthogonality_error": float(result.orthogonality_error),
        "factorization_time": float(timing.factorization_time),
        "lanczos_loop_time": float(timing.lanczos_loop_time),
        "solve_time": float(timing.solve_time),
        "coarse_plu_solve_time": float(timing.coarse_plu_solve_time),
        "refinement_residual_time": float(timing.refinement_residual_time),
        "refinement_correction_solve_time": float(timing.refinement_correction_solve_time),
        "conversion_time": float(timing.conversion_time),
        "total_refinement_steps": int(timing.total_refinement_steps),
        "reorth_time": float(timing.reorth_time),
        "eig_small_time": float(timing.eig_small_time),
        "residual_time": float(timing.residual_time),
        "total_time": float(timing.total_time),
        "process_algorithm_wall": float(process_algorithm_wall),
    }
    print(json.dumps(payload, ensure_ascii=False))


def parse_child_json(stdout: str):
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            return json.loads(line)
    raise RuntimeError(f"Child process did not return JSON. Output was:\n{stdout}")


def run_one_subprocess(args, mode: str, num_threads: int, residual_workers: int, repeat: int):
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--child",
        "--mode",
        mode,
        "--n",
        str(args.n),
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
        str(num_threads),
        "--residual-workers",
        str(residual_workers),
        "--refine-maxit",
        str(args.refine_maxit),
        "--refine-tol",
        str(args.refine_tol),
        "--correction-solve-mode",
        args.correction_solve_mode,
    ]
    env = os.environ.copy()
    for name in THREAD_ENV_NAMES:
        env[name] = str(num_threads)
    env["MP_LANCZOS_NUM_THREADS"] = str(num_threads)

    t0 = time.perf_counter()
    completed = subprocess.run(cmd, capture_output=True, text=True, env=env, check=True)
    process_wall = time.perf_counter() - t0

    row = parse_child_json(completed.stdout)
    row["repeat"] = repeat
    row["process_wall"] = process_wall
    return row


def mean_std(rows, mode: str, key: str):
    values = [row[key] for row in rows if row["mode"] == mode]
    if not values:
        return float("nan"), float("nan")
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return statistics.mean(values), std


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


def run_parent(args) -> None:
    print("=== MP shift-invert iterative refinement: serial vs parallel timing ===")
    print("Base algorithm: MP谱位移迭代精化.py / algorithm5_plu_shift_invert_lanczos")
    print("Other numerical parameters are fixed; only thread/worker counts change.")
    print(
        f"n={args.n}, density={args.density}, sigma={args.sigma}, k={args.k}, "
        f"max_iter={args.max_iter}, tol={args.tol}, which={args.which}"
    )
    print(
        f"refine_maxit={args.refine_maxit}, refine_tol={args.refine_tol}, "
        f"correction_solve_mode={args.correction_solve_mode}, matrix_seed={args.matrix_seed}, "
        f"random_state={args.random_state}"
    )
    print(
        f"no_parallel: num_threads=1, residual_workers=1; "
        f"parallel: num_threads={args.parallel_threads}, residual_workers={args.parallel_workers}"
    )
    print()

    rows = []
    for repeat in range(1, args.repeats + 1):
        no_parallel = run_one_subprocess(args, "no_parallel", 1, 1, repeat)
        parallel = run_one_subprocess(
            args,
            "parallel",
            args.parallel_threads,
            args.parallel_workers,
            repeat,
        )
        rows.extend([no_parallel, parallel])

        speedup = no_parallel["total_time"] / parallel["total_time"]
        print(
            f"repeat={repeat}: "
            f"no_parallel={no_parallel['total_time']:.6f}s, "
            f"parallel={parallel['total_time']:.6f}s, "
            f"speedup={speedup:.3f}x"
        )

    no_mean, no_std = mean_std(rows, "no_parallel", "total_time")
    par_mean, par_std = mean_std(rows, "parallel", "total_time")
    speedup = no_mean / par_mean

    print()
    print("=== Summary by algorithm total_time ===")
    print(f"no_parallel mean = {no_mean:.6f}s, std = {no_std:.6f}s")
    print(f"parallel mean    = {par_mean:.6f}s, std = {par_std:.6f}s")
    print(f"mean speedup     = {speedup:.3f}x")

    csv_path = Path(args.csv)
    save_csv(rows, csv_path)
    print(f"CSV saved to {csv_path.resolve()}")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Timing comparison for MP shift-invert Lanczos with iterative refinement."
    )
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--mode", default="parent", help=argparse.SUPPRESS)
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--density", type=float, default=0.003)
    parser.add_argument("--sigma", type=float, default=0.013)
    parser.add_argument("--k", type=int, default=6)
    parser.add_argument("--max-iter", type=int, default=200)
    parser.add_argument("--tol", type=float, default=1e-5)
    parser.add_argument("--which", choices=["LM", "SM"], default="LM")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--matrix-seed", type=int, default=123)
    parser.add_argument("--num-threads", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument("--residual-workers", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument("--parallel-threads", type=int, default=4)
    parser.add_argument("--parallel-workers", type=int, default=4)
    parser.add_argument("--refine-maxit", type=int, default=3)
    parser.add_argument("--refine-tol", type=float, default=1e-10)
    parser.add_argument("--correction-solve-mode", choices=["low", "high"], default="low")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--csv", default="mp_shift_refinement_parallel_compare_results.csv")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.child:
        run_child(args)
    else:
        run_parent(args)


if __name__ == "__main__":
    main()
