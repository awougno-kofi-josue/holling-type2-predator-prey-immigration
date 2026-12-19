"""figures.py -- generates every figure of the presentation into ../figures"""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from model import *

plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                    "axes.grid": True, "grid.alpha": .25, "figure.dpi": 150, "savefig.bbox": "tight",
                    "axes.titleweight": "bold", "legend.frameon": False})
OUT = "../figures/"
pr = P(**BENCH); beta, delta, A = pr.beta, pr.delta, pr.beta - pr.delta; u0 = pr.u0

def save(name): plt.savefig(OUT + name + ".png", dpi=170); plt.close()


# ---------------- F1: Holling responses ----------------
def fig_holling():
    x = np.linspace(0, 6, 400)
    fig, ax = plt.subplots(1, 3, figsize=(11.0, 3.6), sharex=True, sharey=True)
    f = [0.9*np.minimum(x, 2.5), 1.2*x/(1+0.8*x), 1.4*x**2/(1.5**2+x**2)]
    t = ["Type I", "Type II", "Type III"]
    for i, a_ in enumerate(ax):
        a_.plot(x, f[i], color=ORANGE if i == 1 else GREY, lw=3.2 if i == 1 else 2.2)
        a_.set_title(t[i], color=ORANGE if i == 1 else GREY)
        a_.set_xlabel("prey density $x$")
    ax[0].set_ylabel("intake rate $f(x)$")
    ax[1].axhline(1.2/0.8, color=ORANGE_L, ls="--")
    ax[1].text(2.2, 1.56, "plateau $1/h$", color=ORANGE_D, fontsize=12)
    plt.tight_layout(); save("holling")

# ---------------- F2: four regimes (time series + phase planes) ----------------
REG = {"No immigration": (0, 0), "Prey only": (0.05, 0), "Predator only": (0, 0.05), "Simultaneous": (0.05, 0.05)}
Z0 = [0.5, 0.5]

def nullclines(ax, kind, s1, s2, umax, vmax):
    u = np.linspace(1e-3, umax, 800)
    if kind == "const":
        vp = (1 + u) * (u + s1) / u if s1 > 0 else (1 + u)
        d = delta - A * u; vq = np.where(d > 0, s2 * (1 + u) / np.where(d > 0, d, 1), np.nan) if s2 > 0 else None
    else:
        vp = (1 + u) * (1 + s1 / u**2)
        d = delta - A * u; vq = np.where(d > 0, np.sqrt(s2 * (1 + u) / np.where(d > 0, d, 1)), np.nan)
    ax.plot(u, vp, color=ORANGE, lw=2.2, label="prey nullcline $\\dot u=0$")
    if s2 > 0: ax.plot(u, vq, color=BLUE, lw=2.2, label="predator nullcline $\\dot v=0$")
    else: ax.axvline(u0, color=BLUE, lw=2.2, label="predator nullcline $\\dot v=0$")

def field(ax, kind, s1, s2, umax, vmax, nq=17):
    U, V = np.meshgrid(np.linspace(0.02, umax, nq), np.linspace(0.1, vmax, nq))
    f = rhs(pr, kind, s1, s2)(0, [U, V]); du, dv = f
    N = np.hypot(du, dv) + 1e-12
    ax.quiver(U, V, du/N, dv/N, color=ORANGE_L, alpha=.85, scale=30, width=.004)

def phase(ax, kind, s1, s2, umax, vmax, T=300, ics=None):
    field(ax, kind, s1, s2, umax, vmax); nullclines(ax, kind, s1, s2, umax, vmax)
    ics = ics or [[0.5, 0.5], [0.05, 3.0], [0.9, 1.0]]
    for z0 in ics:
        t, u, v = simulate(pr, kind, s1, s2, z0, T, n=6000)
        m = (u < umax*1.5) & (v < vmax*1.5)
        ax.plot(u[m], v[m], color=GREY, lw=1.1, alpha=.9)
    ax.set_xlim(0, umax); ax.set_ylim(0, vmax)
    ax.set_xlabel("prey $u$"); ax.set_ylabel("predator $v$")

def fig_regimes():
    fig, axes = plt.subplots(2, 4, figsize=(17, 7.2))
    for j, (name, (c1, c2)) in enumerate(REG.items()):
        e1, e2 = pr.e(c1, c2)
        ax = axes[0, j]
        if name == "No immigration":
            T = 40
        else: T = 80
        t, u, v = simulate(pr, "const", e1, e2, Z0, T, n=6000)
        ax.plot(t, u, color=ORANGE, lw=2, label="prey $u$"); ax.plot(t, v, color=BLUE, lw=2, label="predator $v$")
        ax.set_title(name + f"\n$(c_1,c_2)=({c1},{c2})$", fontsize=12); ax.set_xlabel("time $\\tau$")
        if name == "No immigration": ax.set_yscale("log"); ax.set_ylim(1e-4, 1e3)
        if j == 0: ax.set_ylabel("population"); ax.legend(loc="lower left", fontsize=10)
        ax = axes[1, j]
        if name == "No immigration":
            for z0 in [[0.5, 0.5]]:
                t, u, v = simulate(pr, "const", 0, 0, z0, 40, n=8000)
                ax.plot(u, v, color=GREY, lw=1.1)
            ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1e-5, 1e3); ax.set_ylim(1e-4, 1e3)
            uu = np.logspace(-5, 3, 400); ax.plot(uu, 1 + uu, color=ORANGE, lw=2.2); ax.axvline(u0, color=BLUE, lw=2.2)
            ax.plot(u0, 1 + u0, "o", color=ORANGE_D, ms=9, mfc="white", mew=2)
            ax.set_xlabel("prey $u$ (log)"); ax.set_ylabel("predator $v$ (log)")
        else:
            umax, vmax = (0.9, 4.2)
            phase(ax, "const", e1, e2, umax, vmax, T=200)
            us, vs = (eq_const(pr, e1, e2) if (e1 > 0 and e2 > 0) else
                      ((u0, (1+u0)*(u0+e1)/u0) if e2 == 0 else ((delta-e2)/A, 1+(delta-e2)/A)))
            J = jac(pr, "const", e1, e2, us, vs); stable = np.trace(J) < 0
            ax.plot(us, vs, "o", ms=10, color=GREEN if stable else ORANGE_D, mfc=GREEN if stable else "white", mew=2, zorder=5)
    h, l = axes[1, 1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=12); plt.tight_layout(rect=[0, .04, 1, 1]); save("regimes")

# ---------------- F3: equilibrium geometry ----------------
def fig_equilibrium():
    fig, ax = plt.subplots(figsize=(6.6, 5.0))
    e1, e2 = pr.e(0.05, 0.05); us, vs = eq_const(pr, e1, e2)
    u = np.linspace(0.02, 0.2*0.999, 600)
    ax.plot(u, (1+u)*(u+e1)/u, color=ORANGE, lw=2.8, label="prey nullcline $\\dot u=0$")
    ax.plot(u, e2*(1+u)/(delta-A*u), color=BLUE, lw=2.8, label="predator nullcline $\\dot v=0$")
    ax.axvline(u0, color=GREY, ls=":"); ax.text(u0-.004, 5.2, "$u_0$", color=GREY, ha="right", fontsize=14)
    ax.plot(us, vs, "o", color=GREEN, ms=12, zorder=5); ax.annotate("$E^*$", (us, vs), (us+.012, vs+.9), fontsize=16, color=GREEN)
    ax.set_ylim(0, 6); ax.set_xlim(0, 0.215); ax.legend(loc="upper left", fontsize=12); ax.set_xlabel("prey $u$"); ax.set_ylabel("predator $v$")
    ax.set_title("Benchmark $(c_1,c_2)=(0.05,0.05)$: one intersection")
    plt.tight_layout(); save("equilibrium")

# ---------------- F4: stability maps (c1,c2) ----------------
def stab_grid(kind, c1max, c2max, N=260):
    c1 = np.linspace(1e-4, c1max, N); c2 = np.linspace(1e-4, c2max, N)
    S = np.zeros((N, N)); L = np.zeros((N, N)); TR = np.zeros((N, N))
    for i, y in enumerate(c2):
        for j, x in enumerate(c1):
            if kind == "const": s1, s2 = pr.e(x, y); us, vs = eq_const(pr, s1, s2); lyap = s1 > us**2
            else:
                s1, s2 = pr.k(x, y); us, vs = eq_dd(pr, s1, s2, n=3000)[0]; lyap = us**3 < s1*(2+us)
            J = jac(pr, kind, s1, s2, us, vs)
            S[i, j] = (np.trace(J) < 0) and (np.linalg.det(J) > 0); L[i, j] = lyap; TR[i, j] = np.trace(J)
    return c1, c2, S, L, TR

def fig_stabmap():
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
    for ax, kind, (cm1, cm2), ttl in [(axes[0], "const", (0.14, 0.14), "Constant immigration  $C_1=c_1,\\ C_2=c_2$"),
                                      (axes[1], "dd", (0.08, 0.08), "Density-dependent  $C_1=c_1/x,\\ C_2=c_2/y$")]:
        c1, c2, S, L, TR = stab_grid(kind, cm1, cm2, N=150)
        ax.contourf(c1, c2, S, levels=[-.5, .5, 1.5], colors=["#FFE0B2", "#C8E6C9"])
        ax.contourf(c1, c2, L, levels=[.5, 1.5], colors=["#81C784"], alpha=.9)
        us = np.linspace(1e-3, u0*0.9999, 800)
        if kind == "const":
            e1, e2 = hopf_const(pr, us); ok = e1 > 0; cc1, cc2 = pr.c_from_e(e1[ok], e2[ok])
        else:
            k1, k2 = hopf_dd(pr, us); ok = k1 > 0; cc1, cc2 = pr.c_from_k(k1[ok], k2[ok])
        ax.plot(cc1, cc2, color=ORANGE_D, lw=3)
        ax.set_xlim(0, cm1); ax.set_ylim(0, cm2); ax.set_xlabel("$c_1$  (prey immigration)"); ax.set_ylabel("$c_2$  (predator immigration)")
        ax.set_title(ttl, fontsize=13)
        bp = (0.05, 0.05) if kind == "const" else (0.05, 0.05)
        ax.plot(*bp, "*", ms=18, color="k"); ax.annotate("benchmark", bp, (bp[0]+cm1*.04, bp[1]+cm2*.08), fontsize=11)
        ax.text(cm1*.03, cm2*.05, "unstable $E^*$\n→ limit cycle", color=ORANGE_D, fontsize=12, weight="bold")
        ax.text(cm1*.62, cm2*.28, "$E^*$ stable", color=GREEN, fontsize=13, weight="bold")
    h = [Patch(fc="#C8E6C9", label="tr J<0, det J>0 (exact)"), Patch(fc="#81C784", label="Lyapunov sufficient region"),
         plt.Line2D([], [], color=ORANGE_D, lw=3, label="Hopf curve (closed form)")]
    fig.legend(handles=h, loc="lower center", ncol=3, fontsize=12); plt.tight_layout(rect=[0, .06, 1, 1]); save("stabmap")

# ---------------- F5: Hopf bifurcation (amplitude) ----------------
def fig_hopf():
    from scipy.optimize import brentq
    e2 = 0.05
    tr = lambda e1: (lambda uv: (uv[0]+e1)/(1+uv[0]) - e1/uv[0] - e2/uv[1])(eq_const(pr, e1, e2))
    e1H = brentq(tr, 1e-8, .2)
    grid = np.linspace(0.002, 0.045, 44); lo, hi, ust = [], [], []
    for e1 in grid:
        us, vs = eq_const(pr, e1, e2); ust.append(us)
        t, u, v = simulate(pr, "const", e1, e2, [0.6, 3.0], 4000, n=40000)
        m = t > 3000; lo.append(u[m].min()); hi.append(u[m].max())
    c1 = grid / pr.h
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.7))
    ax[0].fill_between(c1, lo, hi, color=ORANGE_L, alpha=.45, label="limit-cycle range of $u$")
    ax[0].plot(c1, lo, color=ORANGE, lw=2); ax[0].plot(c1, hi, color=ORANGE, lw=2)
    ax[0].plot(c1, ust, "--", color=GREY, lw=2, label="$u^*$ (unstable for $c_1<c_1^H$)")
    ax[0].plot(c1[c1 > e1H/pr.h], np.array(ust)[c1 > e1H/pr.h], color=GREEN, lw=3, label="$u^*$ stable")
    ax[0].axvline(e1H/pr.h, color=ORANGE_D, ls=":"); ax[0].text(e1H/pr.h+.002, 0.45, "Hopf\n$c_1^H=%.3f$" % (e1H/pr.h), color=ORANGE_D)
    ax[0].set_xlabel("$c_1$  (with $c_2=0.025$)"); ax[0].set_ylabel("prey $u$ (asymptotic)"); ax[0].legend(fontsize=10.5)
    ax[0].set_title("Supercritical Hopf bifurcation")
    # time series near Hopf
    for e1, col in [(0.8*e1H, ORANGE), (1.25*e1H, GREEN)]:
        t, u, v = simulate(pr, "const", e1, e2, [0.25, 1.4], 400, n=6000)
        ax[1].plot(t, u, color=col, lw=2, label=("$c_1<c_1^H$: sustained oscillation" if e1 < e1H else "$c_1>c_1^H$: damped to $E^*$"))
    ax[1].set_xlabel("time $\\tau$"); ax[1].set_ylabel("prey $u$"); ax[1].legend(fontsize=10.5); ax[1].set_title("Both sides of the threshold")
    plt.tight_layout(); save("hopf"); return e1H

# ---------------- F6: Lyapunov ----------------
def fig_lyapunov():
    e1, e2 = pr.e(0.25, 0.25)       # e1 = 0.125 > u*^2 : Lyapunov region
    us, vs = eq_const(pr, e1, e2)
    cstar = lyap_cstar(pr, "const", e1, us); uc = lyap_ucrit("const", e1, us)
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    uu = np.linspace(0.003, 1.2*uc, 400); vv = np.linspace(0.05, 2.4*vs, 400); U, V = np.meshgrid(uu, vv)
    Vv = lyap_V(pr, us, vs, U, V)
    ax[0].contourf(U, V, Vv, levels=[0, cstar], colors=["#FFE0B2"])
    ax[0].contour(U, V, Vv, levels=[cstar], colors=ORANGE_D, linewidths=2.5)
    ax[0].contour(U, V, Vv, levels=cstar*np.array([.1, .3, .6]), colors=ORANGE_L, linewidths=1)
    ax[0].axvline(uc, color=GREY, ls="--"); ax[0].text(uc*1.02, vs*2.0, "$u=\\varepsilon_1/u^*$", color=GREY, fontsize=11)
    def inside(dirn, frac=.8):
        lo_, hi_ = 0.0, 50.0
        for _ in range(60):
            m = (lo_+hi_)/2; z = np.array([us, vs]) * np.exp(m*np.array(dirn))
            if lyap_V(pr, us, vs, z[0], z[1]) < frac*cstar: lo_ = m
            else: hi_ = m
        return list(np.array([us, vs]) * np.exp(lo_*np.array(dirn)))
    ICS = [inside([1, .6]), inside([-1, -.3]), inside([.8, -1])]
    for z0 in ICS:
        t, u, v = simulate(pr, "const", e1, e2, z0, 30, n=3000); ax[0].plot(u, v, color=BLUE, lw=1.4)
        ax[0].plot(u[0], v[0], "o", color=BLUE, ms=5)
    ax[0].plot(us, vs, "o", color=GREEN, ms=10); ax[0].set_xlabel("prey $u$"); ax[0].set_ylabel("predator $v$")
    ax[0].set_title("Guaranteed basin $\\{V<c^*\\}$"); ax[0].set_xlim(0, 1.2*uc); ax[0].set_ylim(0, 2.4*vs)
    t, u, v = simulate(pr, "const", e1, e2, ICS[0], 25, n=3000)
    ax[1].plot(t, lyap_V(pr, us, vs, u, v), color=ORANGE, lw=2.5); ax[1].set_yscale("log"); ax[1].set_xlabel("time $\\tau$"); ax[1].set_title("$V(t)$ decreases monotonically")
    ax[1].set_ylabel("$V(u(t),v(t))$")
    dv = lyap_dV(pr, "const", e1, e2, us, vs, u, v)
    ax[2].plot(t, dv, color=BLUE, lw=2.5); ax[2].axhline(0, color="k", lw=.8); ax[2].set_xlabel("time $\\tau$"); ax[2].set_title("$\\dot V\\leq 0$ along the orbit"); ax[2].set_ylabel("$\\dot V$")
    plt.tight_layout(); save("lyapunov"); return us, vs, e1, e2, cstar

# ---------------- F7: density dependent regimes ----------------
def fig_dd():
    k1, k2 = pr.k(0.05, 0.05)
    us, vs = eq_dd(pr, k1, k2)[0]
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    t, u, v = simulate(pr, "dd", k1, k2, [0.5, 0.5], 60, n=5000)
    ax[0].plot(t, u, color=ORANGE, lw=2, label="prey $u$"); ax[0].plot(t, v, color=BLUE, lw=2, label="predator $v$")
    ax[0].axhline(us, color=ORANGE, ls=":"); ax[0].axhline(vs, color=BLUE, ls=":"); ax[0].legend(); ax[0].set_xlabel("time $\\tau$"); ax[0].set_title("Density-dependent, $c_1=c_2=0.05$")
    umax, vmax = 0.9, 4.5
    field(ax[1], "dd", k1, k2, umax, vmax); nullclines(ax[1], "dd", k1, k2, umax, vmax)
    for z0 in [[0.5, 0.5], [0.05, 3.0], [0.9, 1.0], [0.1, 0.2]]:
        t, u, v = simulate(pr, "dd", k1, k2, z0, 100, n=5000); ax[1].plot(u, v, color=GREY, lw=1.2)
    ax[1].plot(us, vs, "o", ms=10, color=GREEN); ax[1].set_xlim(0, umax); ax[1].set_ylim(0, vmax); ax[1].set_xlabel("prey $u$"); ax[1].set_ylabel("predator $v$"); ax[1].set_title("Phase plane")
    # Hopf example
    kk = (0.15*0+0.03, 0.2)
    for (c1, c2), col, lab in [((0.004, 0.004), ORANGE, "$c_1=c_2=0.004$ (below Hopf)"), ((0.05, 0.05), GREEN, "$c_1=c_2=0.05$ (above Hopf)")]:
        s1, s2 = pr.k(c1, c2)
        t, u, v = simulate(pr, "dd", s1, s2, [0.25, 1.4], 250, n=9000); ax[2].plot(t, u, color=col, lw=2, label=lab)
    ax[2].set_xlabel("time $\\tau$"); ax[2].set_ylabel("prey $u$"); ax[2].legend(fontsize=10.5); ax[2].set_title("Hopf threshold also exists")
    plt.tight_layout(); save("dd"); return us, vs, k1, k2

# ---------------- F8: global convergence test ----------------
def global_test():
    rng = np.random.default_rng(7); N = 150; ok = 0
    e1, e2 = pr.e(0.05, 0.05); us, vs = eq_const(pr, e1, e2)
    pts = np.exp(np.column_stack([rng.uniform(np.log(0.01), np.log(5), N), rng.uniform(np.log(0.05), np.log(30), N)]))
    for z0 in pts:
        t, u, v = simulate(pr, "const", e1, e2, z0, 3000, n=300)
        ok += (abs(u[-1]-us) < 1e-4 and abs(v[-1]-vs) < 1e-4)
    return ok, N

# ---------------- F9: threshold comparison (single vs simultaneous) ----------------
def fig_thresholds():
    fig, ax = plt.subplots(figsize=(7.4, 5))
    us = np.linspace(delta/(1+A)+1e-4, u0-1e-4, 400)
    e1, e2 = hopf_const(pr, us); c1, c2 = pr.c_from_e(e1, e2)
    ax.plot(c1, c2, color=ORANGE_D, lw=3, label="Hopf curve (simultaneous)")
    ax.plot([c1.min(), c1.max()], [c2.max(), c2.min()] if False else [c2[np.argmin(c1)], c2[np.argmax(c1)]], color=GREY, ls="--", label="additive thresholds (straight line)")
    ax.fill_between(c1, c2, 0.15, color="#C8E6C9", alpha=.8); ax.fill_between(c1, 0, c2, color="#FFE0B2", alpha=.8)
    ax.plot(c1.max(), 0, "o", color=ORANGE_D); ax.plot(0, c2.max(), "o", color=ORANGE_D)
    ax.set_xlim(0, 0.12); ax.set_ylim(0, 0.12)
    ax.set_xlabel("$c_1$"); ax.set_ylabel("$c_2$"); ax.legend(loc="upper right", fontsize=10.5)
    ax.text(0.085, 0.003, "$c_1^{*}=u_0^2/h$", color=ORANGE_D, fontsize=11); ax.text(0.003, 0.077, "$c_2^{*}=\\frac{\\delta r^2}{a(1+\\beta-\\delta)}$", color=ORANGE_D, fontsize=11)
    plt.tight_layout(); save("thresholds")

if __name__ == "__main__":
    fig_holling(); fig_regimes(); fig_equilibrium(); fig_stabmap(); e1H = fig_hopf()
    print("Hopf e1 (c2=0.025):", e1H, "c1H:", e1H/pr.h)
    r = fig_lyapunov(); print("lyap", r)
    d = fig_dd(); print("dd", d)
    print("global conv.", global_test()); fig_thresholds()
    print("single-species thresholds: c1*=", (pr.u0**2)/pr.h, " c2*=", delta/(1+A)*pr.r**2/pr.a)
