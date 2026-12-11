import numpy as np
import scipy.sparse as sp                              # sparse matrix assembly and operations
from sksparse.cholmod import cho_factor                        # sparse Cholesky factorization
from scipy.sparse.linalg import spsolve_triangular             # forward/backward substitution
from scipy.sparse.linalg import splu                                 # sparse LU factorization


def assemble_system(N):
    n = N + 1

    T = sp.diags(                                       # 1D operator (1/h^2)*tridiag(-1, 2, -1)
        [-np.ones(n-1), 2*np.ones(n), -np.ones(n-1)],
        offsets=[-1, 0, 1], format="csr") * (N**2)
    I = sp.eye(n, format="csr")

    A = sp.kron(I, T, format="csr") + sp.kron(T, I, format="csr")                  # 2D operator

    x = np.linspace(0, 1, n)                                                  #grid construction
    X, Y = np.meshgrid(x, x)
    f = ((X**2 + Y**2) * np.sin(X * Y)).ravel()                                # right-hand side

    boundary = np.zeros((n, n), dtype=bool)                              # assign boundary nodes
    boundary[[0,-1], :] = True
    boundary[:, [0,-1]] = True
    boundary = boundary.ravel()
    b = np.zeros(n**2)
    b[boundary] = np.sin(X * Y).ravel()[boundary]

    f = f - A @ b                                # boundary contributions to the right-hand side
    f[boundary] = b[boundary]

    D = sp.diags((~boundary).astype(float), format="csr")         # dirichlet b.c. symmetrically
    B = sp.diags(boundary.astype(float), format="csr")
    A = D @ A @ D + B

    return A, f

def solve_cholesky(A, f):
    factor = cho_factor(A.tocsc())                           # csc format needed for cho_factor
    u = factor.solve(f)
    return u

def exact_solution(N):
    x = np.linspace(0, 1, N+1)
    y = np.linspace(0, 1, N+1)
    X, Y = np.meshgrid(x, y)
    u_exact = np.sin(X * Y).ravel()
    return u_exact

def compute_error(u,u_exact):
    error = np.linalg.norm(u-u_exact, ord=np.inf)    # can lead to multithread, later discussed
    return error

def solve_SSOR(A, f, omega=1.5, tol=1e-10, max_iter=10000):
    D = sp.diags(A.diagonal(), format="csr")                        # matrix splitting A=D+L+U
    L = sp.tril(A, k=-1, format="csr")
    U = sp.triu(A, k=1, format="csr")

    M_forward = D + omega * L                                             # iteration matrices
    M_backward = D + omega * U
    C_forward = (omega - 1) * D + omega * U
    C_backward = (omega - 1) * D + omega * L

    u = np.zeros_like(f)                                                       # initial guess
    f_norm = np.linalg.norm(f, ord=2)

    residuals = [np.linalg.norm(f - A @ u) / f_norm]                   # store initial residual

    for k in range(max_iter):
        u_half = spsolve_triangular(                                           # forward sweep
            M_forward,
            omega * f - C_forward @ u,
            lower=True)
        u = spsolve_triangular(                                               # backward sweep
            M_backward,
            omega * f - C_backward @ u_half,
            lower=False)
        residual = np.linalg.norm(f - A @ u) / f_norm                       # compute residual
        residuals.append(residual)
        if residual < tol:                                                # stopping criterion
            break

    return u, np.asarray(residuals)

def solve_SSOR_fixed_iter(A, f, n_iter, omega=1.5):
    D = sp.diags(A.diagonal(), format="csr")                        # matrix splitting A=D+L+U
    L = sp.tril(A, k=-1, format="csr")
    U = sp.triu(A, k=1, format="csr")

    M_forward = D + omega * L                                             # iteration matrices
    M_backward = D + omega * U
    C_forward = (omega - 1) * D + omega * U
    C_backward = (omega - 1) * D + omega * L

    u = np.zeros_like(f)                                                       # initial guess
    for k in range(n_iter):
        u_half = spsolve_triangular(M_forward, omega * f - C_forward @ u, lower=True)
        u = spsolve_triangular(M_backward, omega * f - C_backward @ u_half, lower=False)
    return u

def setup_SSOR_preconditioner(A, omega=1.5):
    d = A.diagonal()
    D = sp.diags(d, format="csc")
    L = sp.tril(A, k=-1, format="csc")

    tri_solver = splu(D + omega * L, permc_spec="NATURAL", diag_pivot_thresh=0.0)
    c = omega * (2 - omega) * d

    def M_inv(r):
        y = tri_solver.solve(r)
        return tri_solver.solve(c * y, trans="T")
    return M_inv

def solve_CG(A, f, M_inv=None, tol=1e-10, max_iter=10000, return_alphas=False, callback=None):
    u = np.zeros_like(f)
    r = f.copy()
    f_norm = np.linalg.norm(f)
    residuals = [1.0]                                                  #first relative residual

    z = r if M_inv is None else M_inv(r)  # optional preconditioner (if not specified, only CG)
    p = z.copy()
    rz = r @ z
    alphas, alphas_2 = [], []       # tracking of alpha for investigation of CG nonmonotonicity

    for _ in range(max_iter):
        v = A @ p
        alpha = rz / (p @ v)
        if return_alphas:
            alphas.append(alpha)
            alphas_2.append((r @ v) / (v @ v))

        u = u + alpha * p
        r = r - alpha * v
        residuals.append(np.linalg.norm(r) / f_norm)

        if callback is not None:
            callback(u)

        if residuals[-1] <= tol:
            r = f - A @ u
            residuals[-1] = np.linalg.norm(r) / f_norm
            if residuals[-1] <= tol:
                break
            z = r if M_inv is None else M_inv(r)
            p = z.copy()
            rz = r @ z
            continue

        z = r if M_inv is None else M_inv(r)
        rz_new = r @ z
        p = z + (rz_new / rz) * p
        rz = rz_new

    if return_alphas:
        return u, np.asarray(residuals), np.asarray(alphas), np.asarray(alphas_2)
    return u, np.asarray(residuals)

def setup_AS_preconditioner(A, N, p, ell):
    m = N // p                                                     # strip width in grid cells
    col = np.arange(A.shape[0]) % (N + 1)              # grid column (x-index) of each unknown

    subdomains = []
    for s in range(p):
        lo = s * m
        hi = (s + 1) * m - 1 if s < p - 1 else N
        lo, hi = max(0, lo - ell), min(N, hi + ell)

        idx = np.where((col >= lo) & (col <= hi))[0]                    # index set of Omega_i
        A_i = A[idx][:, idx].tocsc()                                       # A_i = R_i A R_i^T
        subdomains.append((idx, splu(A_i)))                             # sparse factorization

    def M_inv(r):
        z = np.zeros_like(r)
        for idx, solver in subdomains:
            z[idx] += solver.solve(r[idx])            # restrict, solve locally, then add back
        return z

    return M_inv

def CG_diagnostic(A, f, tol=1e-10, max_iter=10000):
    u = np.zeros_like(f)
    r = f.copy()
    p = r.copy()

    f_norm = np.linalg.norm(f)
    residuals = [np.linalg.norm(r) / f_norm]
    alphas, alphas_2 = [], []

    for k in range(max_iter):
        v = A @ p
        rr = r @ r
        alpha = rr / (p @ v)
        alpha_2 = (r @ v) / (v @ v)
        alphas.append(alpha)
        alphas_2.append(alpha_2)
        u = u + alpha * p
        r = r - alpha * v
        residuals.append(np.linalg.norm(r) / f_norm)

        if residuals[-1] <= tol:
            break

        beta = (r @ r) / rr
        p = r + beta * p

    return tuple(map(np.asarray, (residuals, alphas, alphas_2)))
