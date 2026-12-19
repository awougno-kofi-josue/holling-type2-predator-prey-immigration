"""
model.py -- Holling type II predator-prey model with simultaneous immigration
Group 5 - MATH776 Mathematical Biology (COMSATS University Islamabad)

Dimensional model (Model (41) of Diz-Pita & Otero-Espinar 2021, alpha = 0):
    x' = r x - a x y/(1+h x) + C1(x)
    y' = b x y/(1+h x) - n y + C2(y)
with  (I)  constant immigration       C1 = c1,   C2 = c2
      (II) density-dependent          C1 = c1/x, C2 = c2/y

Dimensionless form  x = u/h, y = (r/a) v, tau = r t :
    u' = u - u v/(1+u) + F1(u),   v' = beta u v/(1+u) - delta v + F2(v)
    (I)  F1 = e1,    F2 = e2         e1 = h c1/r,   e2 = a c2/r^2
    (II) F1 = k1/u,  F2 = k2/v       k1 = h^2 c1/r, k2 = a^2 c2/r^3
    beta = b/(h r),  delta = n/r
"""
import numpy as np
from scipy.integrate import solve_ivp

# ---------- benchmark parameters (Task 5) ----------
BENCH = dict(r=1.0, a=2.0, b=1.5, n=0.5, h=0.5)

# ---------- colours (orange theme) ----------
ORANGE = "#E65100"; ORANGE_L = "#FF9800"; ORANGE_D = "#BF360C"
BLUE = "#1565C0"; GREY = "#455A64"; LIGHT = "#FFF3E0"; GREEN = "#2E7D32"


class P:
    """parameter container with the derived dimensionless groups"""
    def __init__(self, r=1.0, a=2.0, b=1.5, n=0.5, h=0.5):
        self.r, self.a, self.b, self.n, self.h = r, a, b, n, h
        self.beta = b / (h * r)
        self.delta = n / r
        self.u0 = self.delta / (self.beta - self.delta) if self.beta > self.delta else np.inf

    # conversions c -> dimensionless immigration strengths
    def e(self, c1, c2):                      # constant immigration
        return self.h * c1 / self.r, self.a * c2 / self.r**2

    def k(self, c1, c2):                      # density-dependent immigration
        return self.h**2 * c1 / self.r, self.a**2 * c2 / self.r**3

    def c_from_e(self, e1, e2):
        return e1 * self.r / self.h, e2 * self.r**2 / self.a

    def c_from_k(self, k1, k2):
        return k1 * self.r / self.h**2, k2 * self.r**3 / self.a**2


# =========================== dimensionless vector fields ===========================
def rhs_log(P_, kind, s1, s2):
    """vector field in log-variables p=ln u, q=ln v (keeps trajectories strictly positive)"""
    beta, delta = P_.beta, P_.delta
    def f(t, z):
        u, v = np.exp(z[0]), np.exp(z[1])
        if kind == "const":
            return [1 - v / (1 + u) + s1 / u, beta * u / (1 + u) - delta + s2 / v]
        return [1 - v / (1 + u) + s1 / u**2, beta * u / (1 + u) - delta + s2 / v**2]
    return f


def rhs(P_, kind, s1, s2):
    beta, delta = P_.beta, P_.delta
    def f(t, z):
        u, v = z
        g = u * v / (1 + u)
        if kind == "const":
            return [u - g + s1, beta * g - delta * v + s2]
        return [u - g + s1 / u, beta * g - delta * v + s2 / v]
    return f


def simulate(P_, kind, s1, s2, z0, T, n=4000, rtol=1e-10, atol=1e-12):
    """integrate in log variables; returns t,u,v"""
    sol = solve_ivp(rhs_log(P_, kind, s1, s2), [0, T], np.log(z0), method="LSODA",
                    rtol=rtol, atol=atol, dense_output=True)
    t = np.linspace(0, sol.t[-1], n)
    z = sol.sol(t)
    return t, np.exp(z[0]), np.exp(z[1])


# =========================== equilibria ===========================
def eq_const(P_, e1, e2):
    """unique positive equilibrium for constant immigration, e1,e2>0, beta>delta.
    u* = positive root of (beta-delta)u^2 - [delta-(beta-delta)e1-e2]u - delta e1 = 0"""
    A = P_.beta - P_.delta
    B = -(P_.delta - A * e1 - e2)
    C = -P_.delta * e1
    u = (-B + np.sqrt(B * B - 4 * A * C)) / (2 * A)
    v = (1 + u) * (u + e1) / u
    return u, v


def eq_dd(P_, k1, k2, n=200000):
    """all positive equilibria for density-dependent immigration.
    roots of F(u)=(1+u)(delta-(beta-delta)u)(1+k1/u^2)^2 = k2 on (0,u0)"""
    A = P_.beta - P_.delta
    u0 = P_.delta / A
    u = np.linspace(1e-6, u0 * (1 - 1e-9), n)
    F = (1 + u) * (P_.delta - A * u) * (1 + k1 / u**2) ** 2 - k2
    idx = np.where(np.sign(F[:-1]) * np.sign(F[1:]) < 0)[0]
    from scipy.optimize import brentq
    f = lambda x: (1 + x) * (P_.delta - A * x) * (1 + k1 / x**2) ** 2 - k2
    roots = [brentq(f, u[i], u[i + 1], xtol=1e-14) for i in idx]
    out = [(x, (1 + x) * (1 + k1 / x**2)) for x in roots]
    return out


# =========================== Jacobians ===========================
def jac(P_, kind, s1, s2, u, v):
    beta, delta = P_.beta, P_.delta
    J12 = -u / (1 + u)
    J21 = beta * v / (1 + u) ** 2
    if kind == "const":
        J11 = 1 - v / (1 + u) + u * v / (1 + u) ** 2
        J22 = beta * u / (1 + u) - delta
    else:
        J11 = 1 - v / (1 + u) + u * v / (1 + u) ** 2 - s1 / u**2
        J22 = beta * u / (1 + u) - delta - s2 / v**2
    return np.array([[J11, J12], [J21, J22]])


def classify(J):
    tr, det = np.trace(J), np.linalg.det(J)
    disc = tr * tr - 4 * det
    if det < 0:
        return "saddle"
    if tr < 0:
        return "stable focus" if disc < 0 else "stable node"
    if tr > 0:
        return "unstable focus" if disc < 0 else "unstable node"
    return "centre-like (tr=0)"


# =========================== Hopf curves (closed form) ===========================
def hopf_const(P_, ustar):
    """constant immigration: tr J(E*)=0  <=>  e1 = u*((1+beta-delta)u* - delta)  (e2 from nullcline)"""
    A = P_.beta - P_.delta
    e1 = ustar * ((1 + A) * ustar - P_.delta)
    e2 = (ustar + e1) * (P_.delta - A * ustar) / ustar
    return e1, e2


def hopf_dd(P_, ustar):
    """density-dependent immigration: tr J(E*)=0 <=> k1 (2+u*) = u*^2[(1+2(beta-delta))u* - 2 delta]"""
    A = P_.beta - P_.delta
    k1 = ustar**2 * ((1 + 2 * A) * ustar - 2 * P_.delta) / (2 + ustar)
    v = (1 + ustar) * (1 + k1 / ustar**2)
    k2 = v**2 * (P_.delta - A * ustar) / (1 + ustar)
    return k1, k2


# =========================== Lyapunov function ===========================
def lyap_V(P_, ustar, vstar, u, v):
    B = (1 + ustar) / P_.beta
    return (u - ustar - ustar * np.log(u / ustar)) + B * (v - vstar - vstar * np.log(v / vstar))


def lyap_dV(P_, kind, s1, s2, ustar, vstar, u, v):
    """orbital derivative dV/dt (the cross term vanishes for the weight B=(1+u*)/beta)"""
    B = (1 + ustar) / P_.beta
    if kind == "const":
        Q = vstar / ((1 + u) * (1 + ustar)) - s1 / (u * ustar)
        R = -B * s2 / (v * vstar)
    else:
        Q = vstar / ((1 + u) * (1 + ustar)) - s1 * (u + ustar) / (u**2 * ustar**2)
        R = -B * s2 * (v + vstar) / (v**2 * vstar**2)
    return (u - ustar) ** 2 * Q + R * (v - vstar) ** 2


def lyap_ucrit(kind, s1, ustar):
    """largest u such that the (u-u*)^2 coefficient of dV/dt is <= 0"""
    if kind == "const":
        return s1 / ustar
    return (s1 * (1 + ustar) + np.sqrt(s1**2 * (1 + ustar) ** 2 + 4 * ustar**3 * s1)) / (2 * ustar**2)


def lyap_cstar(P_, kind, s1, ustar):
    """sublevel value c*: {V<c*} lies in {u<u_c}  => estimate of the basin of attraction"""
    uc = lyap_ucrit(kind, s1, ustar)
    if uc <= ustar:
        return 0.0
    return uc - ustar - ustar * np.log(uc / ustar)
