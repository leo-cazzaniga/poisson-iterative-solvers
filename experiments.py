import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb                   # RGB conversion for colour adjustments
from cycler import cycler                                      # custom colour cycle for plots
import time                                                            # CPU time measurements
from threadpoolctl import threadpool_limits               # control of multithreaded execution

from solvers import (
    assemble_system,
    solve_cholesky,
    exact_solution,
    compute_error,
    solve_SSOR,
    solve_SSOR_fixed_iter,
    setup_SSOR_preconditioner,
    solve_CG,
    setup_AS_preconditioner,
    CG_diagnostic,
)

colors = ["#003049", "#669BBC", "#C1121F","#588157", "#BC6C25", "#5A189A"]
plt.rcParams["axes.prop_cycle"] = cycler(color=colors)
plt.rcParams.update({
    "axes.prop_cycle": cycler(color=colors),
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 11,
    "lines.linewidth": 1.8,
    "lines.markersize": 5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.alpha": 0.2,
    "grid.linestyle": "--",
    "legend.frameon": False,
    "figure.figsize": (6, 4),
    "figure.dpi": 150,
    "savefig.bbox": "tight"})


q_values = range(1, 12)
h_values = []
errors = []

for q in q_values:
    N = 2**q
    A, f = assemble_system(N)
    u = solve_cholesky(A, f)
    errors.append(compute_error(u, exact_solution(N)))
    h_values.append(1 / N)

h = np.asarray(h_values)
error = np.asarray(errors)

p = 2
C = 1e-3
reference = C * (h**p)

plt.figure(figsize=(7, 3))
plt.loglog(h, error, 'o-', label='Discretization error')
plt.loglog(h, reference, '--', label=f'Reference slope $p={p}$')
plt.title('Discretization error for different mesh sizes')
plt.xlabel(r'Mesh size $h$')
plt.ylabel(r'$\|u^h-u_{\mathrm{ex}}^h\|_\infty$')
plt.grid(True, which='both', linestyle=':', alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig('Figure1.svg',format='svg', bbox_inches='tight')
plt.savefig('Figure1.png',format='png', bbox_inches='tight')
plt.show()

N_values = [8, 16, 32, 64]

plt.figure(figsize=(7, 5))

for N in N_values:
    A, f = assemble_system(N)
    u, residuals = solve_SSOR(A, f, omega=1.5)
    k = np.arange(len(residuals))
    plt.semilogy(k, residuals, label=f"$N={N}$")

plt.title(r"SSOR convergence history ($\omega=1.5$)")
plt.xlabel(r"Iteration number $k$")
plt.ylabel(r"Relative residual $\|r^k\|_2\;/\;\|f^h\|_2$")
plt.grid(True, which="both", linestyle=":", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig("Figure2.svg", format='svg', bbox_inches="tight")
plt.savefig("Figure2.png", format='png', bbox_inches="tight")
plt.show()

for N in N_values:
    A, f = assemble_system(N)
    u, residuals = solve_SSOR(A, f, omega=1.5)
    k = np.arange(len(residuals))
    ratios = residuals[-5:] / residuals[-6:-1]               # compute the last five residuals
    rho = np.mean(ratios)                         # estimate the asymptotic convergence factor

    # print(f"N = {N}:")                                                  # values for Table 1
    print("Reduction factors:", np.round(ratios, 6))
    print(f"Asymptotic convergence factor: {rho:.6f}\n")
    print(f"Predicted K: {int(np.ceil(np.log(1e-10)/np.log(rho)))}\n")

N_values=[8, 16, 24, 32, 48, 56, 64, 72, 80, 88, 92, 96, 100, 104, 108, 112, 116, 120, 124, 128]

n = []
K = []
K_single = []

cpu_time = []
cpu_time_single = []
cpu_time_fixed = []

for N in N_values:
    A, f = assemble_system(N)
    n.append(A.shape[0])

    start = time.process_time()                                         # (1) default execution
    u, residuals = solve_SSOR(A, f, omega=1.5)
    cpu_time.append(time.process_time() - start)
    K.append(len(residuals) - 1)

    with threadpool_limits(limits=1):                           # (2) single-threaded execution
        start = time.process_time()
        u, residuals = solve_SSOR(A, f, omega=1.5)
        cpu_time_single.append(time.process_time() - start)
        K_single.append(len(residuals) - 1)

    start = time.process_time()                       # (3) fixed iterations, default threading
    solve_SSOR_fixed_iter(A, f, n_iter=K[-1], omega=1.5)
    cpu_time_fixed.append(time.process_time() - start)

n = np.asarray(n)
K = np.asarray(K)
K_single = np.asarray(K_single)
cpu_time = np.asarray(cpu_time)
cpu_time_single = np.asarray(cpu_time_single)
cpu_time_fixed = np.asarray(cpu_time_fixed)

y = cpu_time / K                                                       # CPU time per iteration
y_single = cpu_time_single / K_single
y_fixed = cpu_time_fixed / K


best_error = np.inf
min_points = 4

for i in range(min_points, len(n) - min_points + 1):                # (1) linear fit of default
    coeff1 = np.polyfit(n[:i], y[:i], 1)
    coeff2 = np.polyfit(n[i:], y[i:], 1)
    error1 = np.sum((y[:i] - np.polyval(coeff1, n[:i]))**2)
    error2 = np.sum((y[i:] - np.polyval(coeff2, n[i:]))**2)
    total_error = error1 + error2
    if total_error < best_error:
        best_error = total_error
        breakpoint = i
        best_coeff1 = coeff1
        best_coeff2 = coeff2

C1_first, C0_first = best_coeff1
C1_second, C0_second = best_coeff2
n_star = (n[breakpoint-1] + n[breakpoint]) / 2

C1_single, C0_single = np.polyfit(n, y_single, 1)            # (2) linear fit of single-thread

C1_fixed, C0_fixed = np.polyfit(n, y_fixed, 1)             # (3) linear fit of fixed iteration

N_table = [16, 32, 64, 96, 128]                                           # values for Table 2
print(f"{'N':>5} {'n':>7} {'K_SSOR':>7} {'T_SSOR [s]':>12}")
for N in N_table:
    i = N_values.index(N)
    print(f"{N:5d} {n[i]:7d} "
          f"{K_single[i]:7d} {cpu_time_single[i]:12.6f}")

n_fit1 = np.linspace(min(n), n_star, 200)
n_fit2 = np.linspace(n_star, max(n), 200)
n_fit = np.linspace(min(n), max(n), 200)

fig, ax = plt.subplots(1, 3, figsize=(15, 3.5), sharex=True, sharey=True)
ax[0].plot(n/1000, 1000*y, 'ko', markersize=4, label='Measured CPU time')
ax[0].plot(n_fit1/1000, 1000*(C0_first + C1_first*n_fit1), '--', color='tab:blue', label='First regime')
ax[0].plot(n_fit2/1000, 1000*(C0_second + C1_second*n_fit2), '--', color='tab:red', label='Second regime')
ax[0].set_title('(a) Default execution')
ax[1].plot(n/1000, 1000*y_single, 'ko', markersize=4, label='Measured CPU time')
ax[1].plot(n_fit/1000, 1000*(C0_single + C1_single*n_fit), '--', color='tab:blue', label='Linear fit')
ax[1].set_title('(b) Single-threaded execution')
ax[2].plot(n/1000, 1000*y_fixed, 'ko', markersize=4, label='Measured CPU time')
ax[2].plot(n_fit/1000, 1000*(C0_fixed + C1_fixed*n_fit), '--', color='tab:blue', label='Linear fit')
ax[2].set_title('(c) Without residual evaluation')
for a in ax:
    a.set_xlabel(r'System dimension $n$ [$\times 10^3$]')
    a.set_xticks([0, 5, 10, 15])
    a.set_ylim(bottom=0)
    a.grid(True, linestyle=':', alpha=0.5)
    a.legend(loc='upper left', fontsize=9)
ax[0].set_ylabel(r'CPU time per iteration $T_{\mathrm{CPU}}/K$ [ms]')
fig.suptitle(r'Computational cost per SSOR iteration ($\omega=1.5$)')
plt.tight_layout()
plt.savefig('Figure3.svg', format='svg', bbox_inches='tight')
plt.savefig('Figure3.png', format='png', bbox_inches='tight')
plt.show()

N_values=[8, 16, 24, 32, 48, 56, 64, 72, 80, 88, 92, 96, 100, 104, 108, 112, 116, 120, 124, 128]

residuals_CG, residuals_PCG = {}, {}
n_values, T_CG, T_PCG = [], [], []


for N in N_values:
    A, f = assemble_system(N)
    M_inv = setup_SSOR_preconditioner(A, omega=1.5)
    n_values.append(A.shape[0])

    with threadpool_limits(limits=1):
        start = time.process_time()
        _, residuals_CG[N] = solve_CG(A, f)                  # CG method without preconditioner
        T_CG.append(time.process_time() - start)

        start = time.process_time()
        _, residuals_PCG[N] = solve_CG(A, f, M_inv)     # CG method without SSOR preconditioner
        T_PCG.append(time.process_time() - start)

n_values, T_CG, T_PCG = map(np.asarray, (n_values, T_CG, T_PCG))
K_CG = np.array([len(residuals_CG[N]) - 1 for N in N_values])
K_PCG = np.array([len(residuals_PCG[N]) - 1 for N in N_values])
t_CG = T_CG / K_CG
t_PCG = T_PCG / K_PCG
ratio = t_PCG / t_CG

N_table = [16, 32, 64, 96, 128]                                            # values for Table 2
print(f"{'N':>5} {'n':>7} {'K_CG':>7} {'T_CG [s]':>12} {'K_PCG':>7} {'T_PCG [s]':>12}")
for N in N_table:
    i = N_values.index(N)
    print(f"{N:5d} {n_values[i]:7d} "
          f"{K_CG[i]:7d} {T_CG[i]:12.6f} "
          f"{K_PCG[i]:7d} {T_PCG[i]:12.6f}")

fig, axes = plt.subplots(1, 2, figsize=(11, 3), sharey=True)
for N in N_table:
    axes[0].semilogy(residuals_CG[N], lw=1, label=f"$N={N}$")
    axes[1].semilogy(residuals_PCG[N], lw=1, label=f"$N={N}$")
axes[0].set_title("(a) CG")
axes[1].set_title(r"(b) SSOR-PCG ($\omega=1.5$)")
axes[0].set_ylabel(r"Relative residual $\|r^k\|_2/\|f^h\|_2$")
axes[0].set_ylim(bottom=1e-11)
for ax in axes:
    ax.set_xlabel(r"Iteration number $k$")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend()
plt.tight_layout()
plt.savefig("Figure4.svg", format="svg", bbox_inches="tight")
plt.savefig("Figure4.png", format="png", bbox_inches="tight")
plt.show()

colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
def darken(color, factor=0.75):                         # defining colors for the fitted lines
    return tuple(factor * c for c in to_rgb(color))

T_SSOR = cpu_time_single                                  # SSOR time from previous experiment
t_SSOR = T_SSOR / K              # K is the iteration count for SSOR, from previous experiment
t_CG   = T_CG / K_CG
t_PCG  = T_PCG / K_PCG
t_sum  = t_SSOR + t_CG

n_min = 7000               # chosen to avoid interference from small system size, as discussed
mask = n_values >= n_min
n_fit = np.linspace(n_values[mask].min(), n_values.max(), 200)

fig, ax = plt.subplots(1, 3, figsize=(12, 3.5), sharex=True)

(C1, C0), cov = np.polyfit(n_values[mask], t_SSOR[mask], 1, cov=True)       # panel (a) - SSOR
sigma_C1, sigma_C0 = np.sqrt(np.diag(cov))
predicted = C0 + C1 * n_values[mask]
R2 = 1 - np.sum((t_SSOR[mask] - predicted)**2)/np.sum((t_SSOR[mask] - np.mean(t_SSOR[mask]))**2)

ax[0].plot(n_values/1000, 1000 * t_SSOR,'o-',ms=4,lw=0.5,color=colors[0],label="Measurements")
ax[0].plot(n_fit/1000,1000*(C0+C1*n_fit),'--',color=darken(colors[0]),lw=2,label="Linear fit")

print("SSOR")
print(f"  C0 = {C0:.4e}    {sigma_C0:.4e} s")
print(f"  C1 = {C1:.4e}    {sigma_C1:.4e} s")
print(f"  R   = {R2:.4f}")

(C1, C0), cov = np.polyfit(n_values[mask], t_CG[mask], 1, cov=True)           # panel (b) - CG
sigma_C1, sigma_C0 = np.sqrt(np.diag(cov))
predicted = C0 + C1 * n_values[mask]
R2 = 1 - np.sum((t_CG[mask] - predicted)**2)/np.sum((t_CG[mask] - np.mean(t_CG[mask]))**2)

ax[1].plot(n_values/1000,1000*t_CG,'s-',ms=4,lw=0.5,color=colors[1],label="Measurements")
ax[1].plot(n_fit/1000,1000*(C0+C1*n_fit),'--',color=darken(colors[1]),lw=2,label="Linear fit")

print("CG")
print(f"  C0 = {C0:.4e}    {sigma_C0:.4e} s")
print(f"  C1 = {C1:.4e}    {sigma_C1:.4e} s")
print(f"  R   = {R2:.4f}")

(C1, C0), cov = np.polyfit(n_values[mask], t_PCG[mask], 1, cov=True)  # panel (c) - PCG and sum
sigma_C1, sigma_C0 = np.sqrt(np.diag(cov))
predicted = C0 + C1 * n_values[mask]
R2 = 1 - np.sum((t_PCG[mask] - predicted)**2)/np.sum((t_PCG[mask] - np.mean(t_PCG[mask]))**2)

ax[2].plot(n_values/1000, 1000 * t_PCG,'^-', ms=4, lw=0.5,color=colors[3], label="SSOR-PCG")
ax[2].plot(n_values/1000,1000*t_sum,'D-',ms=4,lw=0.5,color=colors[2], label="SSOR + CG")
ax[2].plot(n_fit/1000,1000*(C0+C1*n_fit),'--',color=darken(colors[3]),lw=2,label="SSOR-PCG fit")

print("SSOR-PCG")
print(f"  C0 = {C0:.4e}    {sigma_C0:.4e} s")
print(f"  C1 = {C1:.4e}    {sigma_C1:.4e} s")
print(f"  R   = {R2:.4f}")

ratio = t_PCG / t_sum                   # quantitative comparison of PCG and sum of (a) and (b)
print(f"Comparison for n >= {n_min}")
print(f"Mean ratio:   {np.mean(ratio[mask]):.4f}")
print(f"Median ratio: {np.median(ratio[mask]):.4f}")
print(f"Std. dev.:    {np.std(ratio[mask], ddof=1):.4f}")

ax[0].set_title("(a) SSOR")
ax[1].set_title("(b) CG")
ax[2].set_title("(c) SSOR-PCG")
for a in ax:
    a.set_xlabel(r"System dimension $n$ [$\times 10^3$]")
    a.set_ylim(bottom=0)
    a.grid(True, which="major", linestyle=":", alpha=0.5)
    a.grid(True, which="minor", linestyle=":", alpha=0.15)
    a.legend(frameon=False, fontsize=9, loc="upper left")
ax[0].set_ylabel(r"$T_{\mathrm{CPU}}/K$ [ms]")
plt.tight_layout()
plt.savefig("Figure5.svg",format="svg", bbox_inches="tight")
plt.savefig("Figure5.png",format="png", bbox_inches="tight")
plt.show()

colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
def darken(color, factor=0.75):                         # defining colors for the fitted lines
    return tuple(factor * c for c in to_rgb(color))

fig, ax = plt.subplots(1, 2, figsize=(12, 4), sharex=True)

n_min = 7000               # chosen to avoid interference from small system size, as discussed
mask = n_values >= n_min

methods = [                                   # indexing methods, arrays, colors and linestyle
    ("SSOR",     K,     T_SSOR, colors[0], "o"),
    ("CG",       K_CG,  T_CG,   colors[1], "s"),
    ("SSOR-PCG", K_PCG, T_PCG,  colors[3], "^")]


data_handles_left = []                                         # panel (a) - iteration counts
fit_handles_left = []

for name, Kvals, T, color, marker in methods:
    data_line,=ax[0].semilogy(n_values/1000,Kvals,marker+'-',ms=4,lw=0.5,color=color,label=name)

    (alpha, log_C), cov = np.polyfit(np.log(n_values[mask]),np.log(Kvals[mask]),1,cov=True)
    C = np.exp(log_C)                                             # power-law fit: K=Cn^alpha
    sigma_alpha = np.sqrt(cov[0, 0])
    log_K = np.log(Kvals[mask])
    log_K_fit = log_C + alpha * np.log(n_values[mask])
    R2 = 1 - np.sum((log_K - log_K_fit)**2)/np.sum((log_K - np.mean(log_K))**2)

    n_fit = np.linspace(n_values[mask].min(), n_values.max(), 100)
    fit_line,=ax[0].semilogy(n_fit/1000,C*n_fit**alpha,'--',color=darken(color),lw=2,
        label=rf'Fit: $n^{{{alpha:.2f}}}$')
    data_handles_left.append(data_line)
    fit_handles_left.append(fit_line)
    print(f"{name:10s} (K): alpha = {alpha:.4f}    {sigma_alpha:.4f}, C = {C:.4e}, R   = {R2:.4f}")

ax[0].set_xlabel(r"System dimension $n$ [$\times 10^3$]")
ax[0].set_ylabel(r"Iteration count $K$")
ax[0].set_title("(a) Iteration count")
ax[0].grid(True, which="major", linestyle=":", alpha=0.5)
ax[0].grid(True, which="minor", linestyle=":", alpha=0.15)
ax[0].legend(handles=data_handles_left+fit_handles_left,fontsize=9,frameon=False,ncol=2,
    loc="lower right")

data_handles_right = []                                                # panel (b) - CPU time
fit_handles_right = []

for name, Kvals, T, color, marker in methods:
    data_line,=ax[1].semilogy(n_values/1000,T,marker+'-',ms=4,lw=0.5,color=color,label=name)

    (alpha, log_C),cov=np.polyfit(np.log(n_values[mask]),np.log(T[mask]), 1, cov=True)
    C = np.exp(log_C)                                             # power-law fit: T=Cn^alpha
    sigma_alpha = np.sqrt(cov[0, 0])
    log_T = np.log(T[mask])
    log_T_fit = log_C + alpha * np.log(n_values[mask])
    R2 = 1 - np.sum((log_T - log_T_fit)**2)/np.sum((log_T - np.mean(log_T))**2)

    n_fit = np.linspace(n_values[mask].min(), n_values.max(), 100)
    fit_line, = ax[1].semilogy(n_fit / 1000, C * n_fit**alpha, '--', color=darken(color), lw=2,
        label=rf'Fit: $n^{{{alpha:.2f}}}$')
    data_handles_right.append(data_line)
    fit_handles_right.append(fit_line)
    print(f"{name:10s} (T): alpha = {alpha:.4f}    {sigma_alpha:.4f}, C = {C:.4e}, R   = {R2:.4f}")

ax[1].set_xlabel(r"System dimension $n$ [$\times 10^3$]")
ax[1].set_ylabel(r"$T_{\mathrm{CPU}}$ [s]")
ax[1].set_title("(b) CPU time")
ax[1].grid(True, which="major", linestyle=":", alpha=0.5)
ax[1].grid(True, which="minor", linestyle=":", alpha=0.15)
ax[1].legend(handles=data_handles_right + fit_handles_right,fontsize=9, frameon=False, ncol=2,
    loc="lower right")
plt.tight_layout()
plt.savefig("Figure6.svg",format="svg", bbox_inches="tight")
plt.savefig("Figure6.png",format="png", bbox_inches="tight")
plt.show()

n_min = 7000
mask = n_values >= n_min

t_CG = T_CG / K_CG

(C1, C0), cov = np.polyfit(n_values[mask], t_CG[mask], 1, cov=True)
sigma_C1, sigma_C0 = np.sqrt(np.diag(cov))

T_pred = K_CG * (C0 + C1 * n_values)     # predicted total CPU time, including fixed overhead
T_no_overhead = K_CG * C1 * n_values     # predicted total CPU time, excluding fixed overhead

def exponent(T):
    return np.polyfit(np.log(n_values[mask]),np.log(T[mask]), 1)[0]

q_measured = exponent(T_CG)
q_predicted = exponent(T_pred)
q_no_overhead = exponent(T_no_overhead)

print(f"C0 = {C0:.4e}    {sigma_C0:.4e} s")
print(f"C1 = {C1:.4e}    {sigma_C1:.4e} s")
print(f"Measured exponent:          {q_measured:.4f}")
print(f"Predicted with overhead:    {q_predicted:.4f}")
print(f"Predicted without overhead: {q_no_overhead:.4f}")

N = 128
A, f = assemble_system(N)
h = 1 / N
p_values=[2, 4, 8, 16]                                                         # divisors of N
ell_values=[0, 1, 2, 4, 8]
u_direct = solve_cholesky(A, f)
disc_error = compute_error(u_direct, exact_solution(N))
fig, axes = plt.subplots(1, len(p_values), figsize=(12, 3.2), sharex=True, sharey=True)
final_diff = {}
for ax, p in zip(axes, p_values):
    for ell in ell_values:
        if ell > N // p:
            continue
        M_inv = setup_AS_preconditioner(A, N, p, ell)
        diff = [np.linalg.norm(u_direct, np.inf)]
        u_AS, res = solve_CG(A, f, M_inv,
                             callback=lambda u: diff.append(np.linalg.norm(u - u_direct,np.inf)))
        final_diff[(p, ell)] = (len(res) - 1, diff[-1])
        ax.semilogy(diff, '-', lw=1.4, label=rf"$\ell={ell}$")
    ax.axhline(disc_error, color='k', ls='--', lw=1, label=r'Discretization error')
    ax.set_title(rf"$p={p}$")
    ax.set_xlabel(r"Iteration number $k$")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
axes[0].set_ylabel(r"$\|\mathbf{u}^{h,k}-\mathbf{u}^h\|_\infty$")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=6, fontsize=12,
    frameon=False, columnspacing=1.5, handlelength=2)
plt.tight_layout(rect=[0, 0.12, 1, 1])
plt.savefig("Figure7.svg", format="svg", bbox_inches="tight")
plt.savefig("Figure7.png", format="png", bbox_inches="tight")
plt.show()

repeats = 5
results = []
with threadpool_limits(limits=1):
    for p in p_values:
        for ell in ell_values:
            if ell > N // p:
                continue
            T_setup, T_pcg = [], []
            for _ in range(repeats):
                t0 = time.process_time()
                M_inv = setup_AS_preconditioner(A, N, p, ell)
                T_setup.append(time.process_time() - t0)
                t0 = time.process_time()
                u, res = solve_CG(A, f, M_inv)
                T_pcg.append(time.process_time() - t0)
            results.append(dict(p=p, ell=ell, delta=ell * h, K=len(res) - 1,
                                T_setup=np.median(T_setup), T_pcg=np.median(T_pcg)))

for r in results:                                                          # values for Table 3
    print(f"{r['p']} & {r['ell']} & {r['delta']:.4f} & {r['K']} & "
          f"{r['T_setup']:.3f} & {r['T_pcg']:.3f} & {r['T_setup'] + r['T_pcg']:.3f} \\\\")

fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), sharex=True)
for p, mk in zip(p_values, ['o', 's', '^', 'D']):
    rs = [r for r in results if r['p'] == p]
    ell = [r['ell'] for r in rs]
    axes[0].plot(ell, [r['K'] for r in rs], f'{mk}-', ms=4, label=rf"$p={p}$")
    axes[1].plot(ell, [1000 * r['T_pcg'] / r['K'] for r in rs], f'{mk}-', ms=4, label=rf"$p={p}$")
    axes[2].plot(ell, [r['T_setup'] + r['T_pcg'] for r in rs], f'{mk}-', ms=4, label=rf"$p={p}$")

axes[0].set_ylabel(r"PCG iterations $K$")
axes[0].set_title("(a) Iterations")
axes[1].set_ylabel(r"$T_{\mathrm{PCG}}/K$ [ms]")
axes[1].set_title("(b) Cost per iteration")
axes[2].set_ylabel(r"$T_{\mathrm{setup}} + T_{\mathrm{PCG}}$ [s]")
axes[2].set_title("(c) Total time")
for ax in axes:
    ax.set_xlabel(r"Overlap $\ell$ (grid layers)")
    ax.set_xticks(ell_values)
    ax.set_ylim(bottom=0)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8, frameon=False)
plt.tight_layout()
plt.savefig("Figure8.svg", format="svg", bbox_inches="tight")
plt.savefig("Figure8.png", format="png", bbox_inches="tight")
plt.show()

methods = {
    "CG":                          lambda:  None,
    "SSOR-PCG ($\\omega=1.5$)":    lambda:  setup_SSOR_preconditioner(A, omega=1.5),
    "AS-PCG ($p=2,\\ \\ell=8$)":   lambda:  setup_AS_preconditioner(A, N, 2, 8),
    "AS-PCG ($p=16,\\ \\ell=2$)":  lambda:  setup_AS_preconditioner(A, N, 16, 2)}

with threadpool_limits(limits=1):
    for name, setup in methods.items():
        T_setup, T_iter = [], []
        for _ in range(repeats):
            t0 = time.process_time()
            M_inv = setup()
            T_setup.append(time.process_time() - t0)
            t0 = time.process_time()
            u, res = solve_CG(A, f, M_inv)
            T_iter.append(time.process_time() - t0)
        K = len(res) - 1
        Ts, Ti = np.median(T_setup), np.median(T_iter)                   # values for Table 4
        print(f"{name} & {K} & {Ts:.3f} & {Ti:.3f} & {1000 * Ti / K:.2f} & {Ts + Ti:.3f} \\\\")



N = 64
A, f = assemble_system(N)

with threadpool_limits(limits=1):
    residuals, alphas, alphas_2 = CG_diagnostic(A, f)

difference = alphas - 2 * alphas_2

observed = np.diff(residuals) > 0
predicted = difference > 0

print(f"CG iterations:       {len(alphas)}")
print(f"Observed increases:  {np.sum(observed)}")
print(f"Predicted increases: {np.sum(predicted)}")
print(f"Agreement:           {np.mean(observed == predicted):.2%}")

fig, ax = plt.subplots(2, 1, figsize=(7, 4), sharex=True)
k = np.arange(len(residuals))
k_alpha = np.arange(len(alphas))
increase_indices = np.where(observed)[0] + 1
ax[0].semilogy(k, residuals, linewidth=1)
ax[0].scatter(
    increase_indices,
    residuals[increase_indices],
    color="#C1121F",
    s=10,
    zorder=3,
    label="Residual increase"
)
ax[0].set_ylabel(r"$\|r^k\|_2/\|f^h\|_2$")
ax[0].legend()
ax[0].grid(True, linestyle=":", alpha=0.5)
ax[1].plot(k_alpha, difference, linewidth=1)
ax[1].axhline(0, color="black", linestyle="--", linewidth=1)
ax[1].set_xlabel("Iteration number")
ax[1].set_ylabel(r"$\alpha_k-2\alpha_k^{(2)}$")
ax[1].grid(True, linestyle=":", alpha=0.5)
ax[1].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
plt.tight_layout()
plt.savefig("FigureB1.svg", format="svg", bbox_inches="tight")
plt.savefig("FigureB1.png", format="png", bbox_inches="tight")
plt.show()

