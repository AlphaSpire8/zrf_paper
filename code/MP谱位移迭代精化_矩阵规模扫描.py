import os
import time
from dataclasses import dataclass
from typing import Optional
from concurrent.futures import ThreadPoolExecutor


# ============================================================
# 先设置线程环境变量：尽量放在 numpy/scipy 导入之前
# ============================================================
def set_parallel_threads_early(num_threads: int = 4) -> None:
    os.environ["OMP_NUM_THREADS"] = str(num_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(num_threads)
    os.environ["MKL_NUM_THREADS"] = str(num_threads)
    os.environ["VECLIB_MAXIMUM_THREADS"] = str(num_threads)
    os.environ["NUMEXPR_NUM_THREADS"] = str(num_threads)


DEFAULT_NUM_THREADS = 4
set_parallel_threads_early(DEFAULT_NUM_THREADS)

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt
from experiment_logger import append_experiment_row, save_experiment_table


def set_parallel_threads(num_threads: int = 4) -> None:
    """
    再次设置线程环境变量。
    最关键的是在 numpy/scipy 导入前已设置过一次。
    """
    os.environ["OMP_NUM_THREADS"] = str(num_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(num_threads)
    os.environ["MKL_NUM_THREADS"] = str(num_threads)
    os.environ["VECLIB_MAXIMUM_THREADS"] = str(num_threads)
    os.environ["NUMEXPR_NUM_THREADS"] = str(num_threads)


@dataclass
class TimingReport:
    factorization_time: float
    lanczos_loop_time: float
    solve_time: float
    reorth_time: float
    eig_small_time: float
    residual_time: float
    total_time: float

    # internal pLU / iterative refinement timing
    coarse_plu_solve_time: float
    refinement_residual_time: float
    refinement_correction_solve_time: float
    conversion_time: float
    total_refinement_steps: int

    def print_report(self) -> None:
        print("=== Timing report: Algorithm 5 (pLU + iterative refinement) ===")
        print(f"pLU factorization time              : {self.factorization_time:.6f} s")
        print(f"Lanczos loop time                   : {self.lanczos_loop_time:.6f} s")
        print(f"  solve time                        : {self.solve_time:.6f} s")
        print(f"    coarse pLU solve                : {self.coarse_plu_solve_time:.6f} s")
        print(f"    refinement residual             : {self.refinement_residual_time:.6f} s")
        print(f"    refinement correction pLU solve : {self.refinement_correction_solve_time:.6f} s")
        print(f"    fp64/fp32 conversions           : {self.conversion_time:.6f} s")
        print(f"    total refinement steps          : {self.total_refinement_steps:d}")
        print(f"  reorth time                       : {self.reorth_time:.6f} s")
        print(f"  small eig time                    : {self.eig_small_time:.6f} s")
        print(f"  residual time                     : {self.residual_time:.6f} s")
        print(f"Total wall time                     : {self.total_time:.6f} s")
        print()


@dataclass
class Algorithm5Result:
    transformed_ritz_values: np.ndarray
    eigenvalues: np.ndarray
    residual_norms: np.ndarray
    alphas: np.ndarray
    betas: np.ndarray
    Q: np.ndarray
    T: np.ndarray
    transformed_ritz_vectors: np.ndarray
    eigenvectors: np.ndarray
    iterations: int
    orthogonality_error: float
    timing: TimingReport


def symmetrize_sparse(A: sp.spmatrix) -> sp.csr_matrix:
    """强制对称化。"""
    A = sp.csr_matrix(A)
    A = 0.5 * (A + A.T)
    A.eliminate_zeros()
    return A.tocsr()


def check_symmetric(A: sp.csr_matrix, tol: float = 1e-12) -> None:
    """轻量对称性检查。"""
    if A.shape[0] != A.shape[1]:
        raise ValueError("A must be square.")
    D = A - A.T
    if D.nnz > 0 and np.max(np.abs(D.data)) > tol:
        raise ValueError("A must be symmetric.")


def full_reorthogonalize(v: np.ndarray, Q_prev: np.ndarray) -> np.ndarray:
    """两遍全重正交化。"""
    if Q_prev.size == 0:
        return v
    c1 = Q_prev.T @ v
    v = v - Q_prev @ c1
    c2 = Q_prev.T @ v
    v = v - Q_prev @ c2
    return v


def tridiagonal_from_alpha_beta(alphas: np.ndarray, betas: np.ndarray, m: int) -> np.ndarray:
    T = np.diag(alphas[:m])
    if m > 1:
        off = betas[:m - 1]
        T += np.diag(off, 1) + np.diag(off, -1)
    return T


def compute_residual_norm_single(A: sp.csr_matrix, x: np.ndarray, lam: float) -> float:
    nx = np.linalg.norm(x)
    if nx > 0:
        x = x / nx
    r = A @ x - lam * x
    return float(np.linalg.norm(r))


def compute_residual_norms_vectorized(
    A: sp.csr_matrix,
    X: np.ndarray,
    lambdas: np.ndarray,
) -> np.ndarray:
    """
    向量化残差计算：
        对每列 x_j 归一化后，计算 ||A x_j - lambda_j x_j||_2
    """
    Xn = X.copy()
    col_norms = np.linalg.norm(Xn, axis=0)
    mask = col_norms > 0
    Xn[:, mask] /= col_norms[mask]

    AX = A @ Xn
    R = AX - Xn * lambdas[np.newaxis, :]
    return np.linalg.norm(R, axis=0)


def compute_residual_norms_parallel(
    A: sp.csr_matrix,
    X: np.ndarray,
    lambdas: np.ndarray,
    max_workers: int = 4,
) -> np.ndarray:
    """
    线程池并行计算每个 Ritz 向量的残差范数。
    """
    k = X.shape[1]
    out = np.empty(k, dtype=np.float64)

    def worker(j: int) -> float:
        return compute_residual_norm_single(A, X[:, j], float(lambdas[j]))

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        vals = list(ex.map(worker, range(k)))
    out[:] = vals
    return out


class PLUIterativeRefinementOperator:
    r"""
    Algorithm 5 的内层算子：
        近似实现 y = (A - sigma I)^{-1} x

    思路：
    1) 先对 H = A - sigma I 做低精度 sparse pLU 分解；
    2) 用低精度 pLU 解得到粗解；
    3) 在高精度下计算残差 r = x - H z；
    4) 再用低精度 pLU 解修正方程 H d = r；
    5) 高精度更新 z <- z + d。

    这里的 pLU 指带置换的 LU 分解。SciPy 的 splu 满足
        P_r * H * P_c = L * U
    因此本质上就是带置换的 sparse pLU。
    """

    def __init__(
        self,
        A: sp.csr_matrix,
        sigma: float,
        low_dtype=np.float32,
        high_dtype=np.float64,
        refine_maxit: int = 3,
        refine_tol: float = 1e-10,
        correction_solve_mode: str = "low",
    ):
        self.A = A.tocsc()
        self.sigma = float(sigma)
        self.low_dtype = low_dtype
        self.high_dtype = high_dtype
        self.refine_maxit = int(refine_maxit)
        self.refine_tol = float(refine_tol)
        self.correction_solve_mode = str(correction_solve_mode).lower()
        if self.correction_solve_mode not in {"low", "high"}:
            raise ValueError("correction_solve_mode must be 'low' or 'high'.")

        n = A.shape[0]
        H = (self.A - self.sigma * sp.eye(n, format="csc")).tocsc()

        # 高精度矩阵：用于残差计算
        self.shifted_high = H.astype(self.high_dtype).tocsc()

        # 低精度矩阵：用于 pLU 分解与修正求解
        self.shifted_low = H.astype(self.low_dtype).tocsc()

        self.factor = None
        self.correction_factor = None

        # 记录 pLU 置换信息（SuperLU 给出）
        self.perm_r = None
        self.perm_c = None

        # timing
        self.coarse_plu_solve_time = 0.0
        self.refinement_residual_time = 0.0
        self.refinement_correction_solve_time = 0.0
        self.conversion_time = 0.0
        self.total_refinement_steps = 0

    def factorize(self) -> float:
        t0 = time.perf_counter()

        # 这里的 splu 本质上就是 sparse pLU / PLU 分解
        self.factor = spla.splu(self.shifted_low)
        self.correction_factor = self.factor
        if self.correction_solve_mode == "high":
            self.correction_factor = spla.splu(self.shifted_high)

        # 保存置换信息，便于说明这是 pLU 而不是“无置换 LU”
        self.perm_r = self.factor.perm_r.copy()
        self.perm_c = self.factor.perm_c.copy()

        return time.perf_counter() - t0

    def apply(self, x: np.ndarray) -> np.ndarray:
        if self.factor is None:
            raise RuntimeError("pLU factorization has not been computed.")

        x_high = np.asarray(x, dtype=self.high_dtype)
        rhs_norm = max(float(np.linalg.norm(x_high)), 1e-30)

        # --------------------------------------------------------
        # Step 1: 低精度粗解
        # --------------------------------------------------------
        t0 = time.perf_counter()
        x_low = x_high.astype(self.low_dtype, copy=False)
        self.conversion_time += time.perf_counter() - t0

        t0 = time.perf_counter()
        z_low = self.factor.solve(x_low)
        self.coarse_plu_solve_time += time.perf_counter() - t0

        t0 = time.perf_counter()
        z = np.asarray(z_low, dtype=self.high_dtype)
        self.conversion_time += time.perf_counter() - t0

        # --------------------------------------------------------
        # Step 2: 高精度残差 + 低精度修正 + 高精度更新
        # --------------------------------------------------------
        used_steps = 0
        for _ in range(self.refine_maxit):
            t0 = time.perf_counter()
            r = x_high - self.shifted_high @ z
            self.refinement_residual_time += time.perf_counter() - t0

            if np.linalg.norm(r) <= self.refine_tol * rhs_norm:
                break

            t0 = time.perf_counter()
            if self.correction_solve_mode == "low":
                r_corr = np.asarray(r, dtype=self.low_dtype)
            else:
                r_corr = np.asarray(r, dtype=self.high_dtype)
            self.conversion_time += time.perf_counter() - t0

            t0 = time.perf_counter()
            d_corr = self.correction_factor.solve(r_corr)
            self.refinement_correction_solve_time += time.perf_counter() - t0

            t0 = time.perf_counter()
            d = np.asarray(d_corr, dtype=self.high_dtype)
            self.conversion_time += time.perf_counter() - t0

            z += d
            used_steps += 1

        self.total_refinement_steps += used_steps
        return np.asarray(z, dtype=np.float64)


def algorithm5_plu_shift_invert_lanczos(
    A: sp.spmatrix,
    sigma: float,
    k: int = 5,
    max_iter: int = 100,
    tol: float = 1e-10,
    reorthogonalize: bool = True,
    random_state: Optional[int] = None,
    num_threads: int = 4,
    residual_workers: int = 4,
    residual_mode: str = "vectorized",   # "vectorized" or "parallel"
    which: str = "LM",
    refine_maxit: int = 3,
    refine_tol: float = 1e-10,
    correction_solve_mode: str = "low",
    low_dtype=np.float32,
    high_dtype=np.float64,
    verbose: bool = True,
) -> Algorithm5Result:
    """
    Algorithm 5:
        带内层迭代精化的混合精度 pLU shift-and-invert Lanczos

    参数说明
    ----------
    A : sparse matrix
        实对称稀疏矩阵
    sigma : float
        位移参数
    k : int
        提取的特征对个数
    max_iter : int
        最大 Lanczos 步数
    tol : float
        外层停止阈值：基于原问题残差
    reorthogonalize : bool
        是否执行全重正交化
    random_state : int or None
        随机种子
    num_threads : int
        BLAS / OpenMP 线程数
    residual_workers : int
        并行残差计算线程数
    residual_mode : {"vectorized", "parallel"}
        残差计算方式
    which : {"LM", "SM"}
        取变换后算子的最大模 / 最小模 Ritz 值
    refine_maxit : int
        每次内层迭代精化最多步数
    refine_tol : float
        内层残差停止阈值
    low_dtype : np.dtype
        低精度类型，常用 np.float32
    high_dtype : np.dtype
        高精度类型，常用 np.float64
    verbose : bool
        是否输出每步信息
    """
    total_t0 = time.perf_counter()
    set_parallel_threads(num_threads)

    A = symmetrize_sparse(A)
    check_symmetric(A)

    n = A.shape[0]
    rng = np.random.default_rng(random_state)

    # --------------------------------------------------------
    # 构造 Algorithm 5 内层算子：低精度 pLU + 高精度残差迭代精化
    # --------------------------------------------------------
    op = PLUIterativeRefinementOperator(
        A=A,
        sigma=sigma,
        low_dtype=low_dtype,
        high_dtype=high_dtype,
        refine_maxit=refine_maxit,
        refine_tol=refine_tol,
        correction_solve_mode=correction_solve_mode,
    )
    factorization_time = op.factorize()

    Q = np.zeros((n, max_iter + 1), dtype=np.float64)
    alphas = np.zeros(max_iter, dtype=np.float64)
    betas = np.zeros(max_iter, dtype=np.float64)

    q = rng.standard_normal(n)
    q /= np.linalg.norm(q)
    Q[:, 0] = q

    q_prev = np.zeros(n, dtype=np.float64)
    beta_prev = 0.0

    solve_time = 0.0
    reorth_time = 0.0
    eig_small_time = 0.0
    residual_time = 0.0

    actual_iter = 0
    loop_t0 = time.perf_counter()

    for j in range(max_iter):
        qj = Q[:, j]

        # -----------------------------------------
        # Apply shift-invert operator by Algorithm 5 inner solve
        # solve (A - sigma I) z = qj approximately
        # -----------------------------------------
        t0 = time.perf_counter()
        z = op.apply(qj)
        solve_time += time.perf_counter() - t0

        # Lanczos 三项递推
        if j > 0:
            z = z - beta_prev * q_prev

        alpha = float(np.dot(qj, z))
        z = z - alpha * qj

        if reorthogonalize:
            t0 = time.perf_counter()
            z = full_reorthogonalize(z, Q[:, :j + 1])
            reorth_time += time.perf_counter() - t0

        beta = float(np.linalg.norm(z))

        alphas[j] = alpha
        actual_iter = j + 1

        if beta > 1e-30:
            betas[j] = beta
            Q[:, j + 1] = z / beta
            q_prev = qj
            beta_prev = beta

        # 当前 Ritz 分析
        t0 = time.perf_counter()
        Tj = tridiagonal_from_alpha_beta(alphas, betas, actual_iter)
        evals, evecs = np.linalg.eigh(Tj)
        eig_small_time += time.perf_counter() - t0

        if which.upper() == "LM":
            idx = np.argsort(np.abs(evals))[::-1][:k]
        elif which.upper() == "SM":
            idx = np.argsort(np.abs(evals))[:k]
        else:
            raise ValueError("which must be 'LM' or 'SM'.")

        theta = evals[idx]
        G = evecs[:, idx]
        Y = Q[:, :actual_iter] @ G

        # shift-invert 下，变换问题与原问题特征向量相同
        X = Y.copy()

        # 恢复原问题特征值
        lambdas = sigma + 1.0 / theta

        t0 = time.perf_counter()
        if residual_mode == "vectorized":
            residual_norms = compute_residual_norms_vectorized(A, X, lambdas)
        elif residual_mode == "parallel":
            residual_norms = compute_residual_norms_parallel(
                A, X, lambdas, max_workers=residual_workers
            )
        else:
            raise ValueError("residual_mode must be 'vectorized' or 'parallel'.")
        residual_time += time.perf_counter() - t0

        max_res = float(np.max(residual_norms))

        if verbose:
            print(
                f"[Iter {j+1:3d}] "
                f"alpha={alpha:.6e}, beta={beta:.6e}, "
                f"max_res={max_res:.6e}"
            )

        if beta <= 1e-30:
            if verbose:
                print("Lucky breakdown detected.")
            break

        if max_res < tol:
            if verbose:
                print("Convergence reached.")
            break

    lanczos_loop_time = time.perf_counter() - loop_t0

    # --------------------------------------------------------
    # 最终提取
    # --------------------------------------------------------
    m = actual_iter
    Qm = Q[:, :m]
    T = tridiagonal_from_alpha_beta(alphas, betas, m)

    t0 = time.perf_counter()
    evals, evecs = np.linalg.eigh(T)
    eig_small_time += time.perf_counter() - t0

    if which.upper() == "LM":
        idx = np.argsort(np.abs(evals))[::-1][:k]
    else:
        idx = np.argsort(np.abs(evals))[:k]

    theta = evals[idx]
    G = evecs[:, idx]
    Y = Qm @ G
    X = Y.copy()
    lambdas = sigma + 1.0 / theta

    t0 = time.perf_counter()
    if residual_mode == "vectorized":
        residual_norms = compute_residual_norms_vectorized(A, X, lambdas)
    else:
        residual_norms = compute_residual_norms_parallel(
            A, X, lambdas, max_workers=residual_workers
        )
    residual_time += time.perf_counter() - t0

    orth_err = float(np.linalg.norm(Qm.T @ Qm - np.eye(m), ord=2))
    total_time = time.perf_counter() - total_t0

    timing = TimingReport(
        factorization_time=factorization_time,
        lanczos_loop_time=lanczos_loop_time,
        solve_time=solve_time,
        reorth_time=reorth_time,
        eig_small_time=eig_small_time,
        residual_time=residual_time,
        total_time=total_time,
        coarse_plu_solve_time=op.coarse_plu_solve_time,
        refinement_residual_time=op.refinement_residual_time,
        refinement_correction_solve_time=op.refinement_correction_solve_time,
        conversion_time=op.conversion_time,
        total_refinement_steps=op.total_refinement_steps,
    )

    return Algorithm5Result(
        transformed_ritz_values=theta,
        eigenvalues=lambdas,
        residual_norms=residual_norms,
        alphas=alphas[:m].copy(),
        betas=betas[:m].copy(),
        Q=Qm,
        T=T,
        transformed_ritz_vectors=Y,
        eigenvectors=X,
        iterations=m,
        orthogonality_error=orth_err,
        timing=timing,
    )


def make_test_symmetric_matrix(
    n: int = 1500,
    density: float = 0.002,
    seed: int = 42
) -> sp.csr_matrix:
    """
    构造一个实对称稀疏测试矩阵，不要求 SPD。
    """
    rng = np.random.default_rng(seed)
    S = sp.random(n, n, density=density, format="csr", random_state=rng)
    S.data = rng.standard_normal(S.nnz)
    A = (S + S.T).tocsr()
    d = rng.uniform(-2.0, 2.0, size=n)
    A = A + sp.diags(d, format="csr")
    A = symmetrize_sparse(A)
    return A


def run_size_sweep_experiment(
    sizes,
    density: float = 0.003,
    sigma: float = 0.013,
    k: int = 6,
    max_iter: int = 200,
    tol: float = 1e-5,
    reorthogonalize: bool = True,
    random_state: int = 42,
    matrix_seed: int = 123,
    num_threads: int = 4,
    residual_workers: int = 4,
    residual_mode: str = "vectorized",
    which: str = "LM",
    refine_maxit: int = 3,
    refine_tol: float = 1e-10,
    low_dtype=np.float32,
    high_dtype=np.float64,
    log_path: Optional[str] = None,
):
    """
    固定其他参数，只改变矩阵规模，统计每个规模下的
    收敛迭代次数、总时间和最终最大残差。
    """
    iterations_list = []
    elapsed_times = []
    max_residuals = []
    experiment_rows = []

    for n in sizes:
        print("=" * 70)
        print(f"开始实验：矩阵规模 n = {n}")
        print(f"Generating sparse symmetric matrix: n={n}, density={density} ...")
        A = make_test_symmetric_matrix(n=n, density=density, seed=matrix_seed)
        print("Matrix generated.")
        print("nnz =", A.nnz)
        print(f"Using shift sigma = {sigma}")
        print()

        result = algorithm5_plu_shift_invert_lanczos(
            A=A,
            sigma=sigma,
            k=k,
            max_iter=max_iter,
            tol=tol,
            reorthogonalize=reorthogonalize,
            random_state=random_state,
            num_threads=num_threads,
            residual_workers=residual_workers,
            residual_mode=residual_mode,
            which=which,
            refine_maxit=refine_maxit,
            refine_tol=refine_tol,
            low_dtype=low_dtype,
            high_dtype=high_dtype,
            verbose=False,
        )

        iterations_list.append(result.iterations)
        elapsed_times.append(result.timing.total_time)
        max_residuals.append(float(np.max(result.residual_norms)))
        row = {
            "n": int(n),
            "density": float(density),
            "sigma": float(sigma),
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
        }
        experiment_rows.append(row)
        if log_path is not None:
            append_experiment_row(row, save_path=log_path)

        print(f"收敛迭代次数 = {result.iterations}")
        print(f"总时间 = {result.timing.total_time:.6f} s")
        print(f"最大残差 = {np.max(result.residual_norms):.6e}")
        print(f"正交误差 = {result.orthogonality_error:.6e}")
        print()

    return (
        np.array(iterations_list, dtype=int),
        np.array(elapsed_times, dtype=float),
        np.array(max_residuals, dtype=float),
        experiment_rows,
    )

def plot_metric_vs_size(
    sizes,
    values,
    ylabel: str,
    title: str,
    save_path: str,
    show_plot: bool = False,
) -> None:
    """
    绘制“矩阵大小 - 指标”图像。
    show_plot=False 时更适合终端 / 服务器环境。
    """
    plt.figure(figsize=(8, 6))
    plt.plot(sizes, values, marker="o")
    plt.xlabel("Matrix size n")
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
    num_threads = 4
    residual_workers = 4

    set_parallel_threads(num_threads)

    print("Parallel thread settings:")
    print("OMP_NUM_THREADS =", os.environ.get("OMP_NUM_THREADS"))
    print("OPENBLAS_NUM_THREADS =", os.environ.get("OPENBLAS_NUM_THREADS"))
    print("MKL_NUM_THREADS =", os.environ.get("MKL_NUM_THREADS"))
    print("NUMEXPR_NUM_THREADS =", os.environ.get("NUMEXPR_NUM_THREADS"))
    print("Residual workers =", residual_workers)
    print()

    # 只改变矩阵规模，其余参数保持不变
    sizes = list(range(1000, 10001, 1000))
    density = 0.003
    sigma = 0.013
    log_path = "experiment_log.csv"

    print("Inner solver = low-precision sparse pLU + high-precision iterative refinement")
    print("固定其余参数，只改变矩阵规模：", sizes)
    print(f"实验日志将追加保存到: {log_path}")
    print()

    iterations, elapsed_times, max_residuals, experiment_rows = run_size_sweep_experiment(
        sizes=sizes,
        density=density,
        sigma=sigma,
        k=6,
        max_iter=200,
        tol=1e-5,
        reorthogonalize=True,
        random_state=42,
        matrix_seed=123,
        num_threads=num_threads,
        residual_workers=residual_workers,
        residual_mode="vectorized",
        which="LM",
        refine_maxit=3,
        refine_tol=1e-10,
        low_dtype=np.float32,
        high_dtype=np.float64,
        log_path=log_path,
    )

    print("=" * 70)
    print("矩阵规模扫描统计：")
    for n, iters, t, res in zip(sizes, iterations, elapsed_times, max_residuals):
        print(
            f"n = {n:6d}, iterations = {iters:4d}, "
            f"total_time = {t:.6f} s, max_residual = {res:.6e}"
        )
    print()

    save_experiment_table(
        experiment_rows,
        save_path="experiment_a_results.csv",
    )
    print("实验结果表已保存到: experiment_a_results.csv")

    plot_metric_vs_size(
        sizes,
        iterations,
        ylabel="Convergence iterations",
        title="Matrix size vs convergence iterations",
        save_path="matrix_size_vs_iterations.png",
        show_plot=False,
    )
    plot_metric_vs_size(
        sizes,
        elapsed_times,
        ylabel="Total time (s)",
        title="Matrix size vs total time",
        save_path="matrix_size_vs_total_time.png",
        show_plot=False,
    )
    plot_metric_vs_size(
        sizes,
        max_residuals,
        ylabel="Maximum residual norm",
        title="Matrix size vs maximum residual norm",
        save_path="matrix_size_vs_max_residual.png",
        show_plot=False,
    )


if __name__ == "__main__":
    main()
