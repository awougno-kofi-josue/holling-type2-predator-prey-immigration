"""verify.py -- numerical checks of every analytical statement used in the presentation"""
import numpy as np
from scipy.integrate import solve_ivp
from model import *

pr = P(**BENCH); beta, delta = pr.beta, pr.delta
print("beta=%.3f delta=%.3f u0=delta/(beta-delta)=%.3f" % (beta, delta, pr.u0))

# 1. non-dimensionalisation: dimensional ODE vs rescaled dimensionless ODE
c1, c2 = 0.05, 0.05
r, a, b, n, h = pr.r, pr.a, pr.b, pr.n, pr.h
def dim(t, s):
    x, y = s; g = x*y/(1+h*x)
    return [r*x - a*g + c1, b*g - n*y + c2]
x0, y0 = 1.0, 0.4
sd = solve_ivp(dim, [0, 40], [x0, y0], rtol=1e-11, atol=1e-13, dense_output=True)
e1, e2 = pr.e(c1, c2)
t, u, v = simulate(pr, "const", e1, e2, [h*x0, a*y0/r], 40*r, n=400)
xs = sd.sol(t/r)
err = max(np.max(abs(u/h - xs[0])), np.max(abs(v*r/a - xs[1])))
print("1. nondimensionalisation: max |dimensional - rescaled| = %.2e" % err)

# 2. equilibrium & Jacobian (constant immigration)
u_, v_ = eq_const(pr, e1, e2)
res = rhs(pr, "const", e1, e2)(0, [u_, v_])
J = jac(pr, "const", e1, e2, u_, v_)
print("2. E*=(%.5f,%.5f) residual=%.1e  tr=%.4f det=%.4f  %s" % (u_, v_, max(abs(np.array(res))), np.trace(J), np.linalg.det(J), classify(J)))
Jn = np.zeros((2, 2)); f = rhs(pr, "const", e1, e2)
for j in range(2):
    dz = np.zeros(2); dz[j] = 1e-7
    Jn[:, j] = (np.array(f(0, [u_, v_] + dz)) - np.array(f(0, [u_, v_] - dz))) / 2e-7
print("   Jacobian vs finite differences: %.1e" % np.max(abs(Jn - J)))

# 3. closed-form identity for J11 and trace criterion
J11c = (u_ + e1) / (1 + u_) - e1 / u_
print("3. J11 closed form error %.1e ; trace<0 <=> e1 > u*((1+beta-delta)u*-delta): %s" %
      (abs(J11c - J[0, 0]), e1 > u_*((1+beta-delta)*u_ - delta)))

# 4. uniqueness of E* over a dense grid (constant immigration)
cnt = 0
for E1 in np.logspace(-4, 1, 40):
    for E2 in np.logspace(-4, 1, 40):
        uu, vv = eq_const(pr, E1, E2)
        assert 0 < uu < pr.u0 and vv > 0
        cnt += 1
print("4. existence/uniqueness: u* in (0,u0) for %d (e1,e2) pairs" % cnt)

# 5. Hopf curve: tr=0 on the curve, det>0
ok = True
for us in np.linspace(delta/(1+beta-delta)+1e-3, pr.u0-1e-3, 25):
    E1, E2 = hopf_const(pr, us)
    uu, vv = eq_const(pr, E1, E2)
    JJ = jac(pr, "const", E1, E2, uu, vv)
    ok &= abs(uu-us) < 1e-9 and abs(np.trace(JJ)) < 1e-9 and np.linalg.det(JJ) > 0
print("5. closed-form Hopf curve verified (tr=0, det>0): %s" % ok)

# 6. Lyapunov derivative formula vs finite difference along flow
rng = np.random.default_rng(1)
maxerr = 0
for kind, s1, s2 in [("const", 0.025, 0.1), ("dd", 0.0125, 0.2)]:
    if kind == "const": us_, vs_ = eq_const(pr, s1, s2)
    else: us_, vs_ = eq_dd(pr, s1, s2)[0]
    f = rhs(pr, kind, s1, s2)
    for _ in range(200):
        uu, vv = rng.uniform(0.02, 1.5), rng.uniform(0.3, 4)
        du, dv = f(0, [uu, vv])
        eps = 1e-6
        dV = (lyap_V(pr, us_, vs_, uu+eps*du, vv+eps*dv) - lyap_V(pr, us_, vs_, uu-eps*du, vv-eps*dv))/(2*eps)
        maxerr = max(maxerr, abs(dV - lyap_dV(pr, kind, s1, s2, us_, vs_, uu, vv)))
print("6. orbital derivative formulas (const & density-dep.): max error %.1e" % maxerr)

# 7. density-dependent: equilibrium count over a grid, Lyapunov-vs-Jacobian consistency
multi = 0; tot = 0; viol = 0
for K1 in np.logspace(-4, 1, 30):
    for K2 in np.logspace(-4, 1.5, 30):
        eqs = eq_dd(pr, K1, K2, n=20000); tot += 1
        multi += len(eqs) != 1
        for (uu, vv) in eqs:
            JJ = jac(pr, "dd", K1, K2, uu, vv)
            if uu**3 < K1*(2+uu) and not (np.trace(JJ) < 0 and np.linalg.det(JJ) > 0): viol += 1
print("7. density-dependent: %d/%d grid points with !=1 equilibria; Lyapunov cond. => stable violations: %d" % (multi, tot, viol))

# 8. Lyapunov condition implies stability (const)
viol = 0
for E1 in np.logspace(-3, 0.5, 60):
    for E2 in np.logspace(-3, 0.5, 60):
        uu, vv = eq_const(pr, E1, E2)
        if E1 > uu**2:
            JJ = jac(pr, "const", E1, E2, uu, vv)
            viol += not (np.trace(JJ) < 0 and np.linalg.det(JJ) > 0)
print("8. e1>u*^2 => stable: violations = %d" % viol)

# 9. density-dependent: tr<0 => det>0 (grid), Hopf curve closed form, intercepts
bad = 0; cnt = 0
for K1 in np.logspace(-4, 0.5, 50):
    for K2 in np.logspace(-4, 1.5, 50):
        for (uu, vv) in eq_dd(pr, K1, K2, n=6000):
            JJ = jac(pr, "dd", K1, K2, uu, vv); cnt += 1
            if np.trace(JJ) < 0 and np.linalg.det(JJ) <= 0: bad += 1
print("9. density-dependent: tr<0 and det<=0 at %d of %d equilibria" % (bad, cnt))
ok = True
for us in np.linspace(2*delta/(1+2*(beta-delta))+1e-3, pr.u0-1e-3, 20):
    K1, K2 = hopf_dd(pr, us); eqs = eq_dd(pr, K1, K2); 
    uu, vv = min(eqs, key=lambda e: abs(e[0]-us))
    JJ = jac(pr, "dd", K1, K2, uu, vv); ok &= abs(np.trace(JJ)) < 1e-6 and np.linalg.det(JJ) > 0
print("   density-dependent Hopf curve verified:", ok)
A = beta - delta
print("   DD intercepts: c1*=r u0^3/((2+u0)h^2)=%.5f ; c2*=%.5f" % (pr.r*pr.u0**3/((2+pr.u0)*pr.h**2), delta*(1+2*A+2*delta)/(1+2*A)**2*pr.r**3/pr.a**2))
k1, k2 = pr.k(0.05, 0.05); us, vs = eq_dd(pr, k1, k2)[0]; JJ = jac(pr, "dd", k1, k2, us, vs)
print("   DD benchmark E*=(%.5f,%.5f) eig=%s u*^3<k1(2+u*): %s" % (us, vs, np.linalg.eigvals(JJ), us**3 < k1*(2+us)))
e1, e2 = pr.e(0.05, 0.05); us, vs = eq_const(pr, e1, e2)
print("   const benchmark: x*=%.4f y*=%.4f ; Lyapunov e1>u*^2? %s (e1=%.4f, u*^2=%.4f)" % (us/pr.h, vs*pr.r/pr.a, e1 > us**2, e1, us**2))
print("   single-species thresholds: c1*=%.4f c2*=%.4f" % (pr.u0**2*pr.r/pr.h, delta*pr.r**2/(pr.a*(1+A))))
