import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
import time

start_time = time.time()

# ---------------- Parameters ----------------

k = 0
sigma = 0.5
L0 = 0.8
y0 = 0.51
Lambda = 0.0

rMax = 1 / np.sqrt(Lambda) if Lambda > 0 else 5.0

# ---------------- Normalization constant c_sigma ----------------

def integrand_csigma(s):
    return s**sigma / np.sqrt(1 - s)

c_sigma = 2 * np.pi * quad(
    integrand_csigma, 0, 1, epsabs=1e-14, epsrel=1e-14
)[0]

print("c_sigma =", c_sigma)

# ---------------- Matter quantities rho and p ----------------

def rho(y, r):
    epsL = np.sqrt(L0 / r**2)
    epsU = np.exp(y)

    if epsU <= epsL:
        return 0.0

    def f1(xi):
        return (
            (1 - xi * np.exp(-y))**k
            * xi**2
            * (xi**2 - L0 / r**2)**(sigma + 0.5)
        )

    val = quad(f1, epsL, epsU, epsabs=1e-12, epsrel=1e-12, limit=200)[0]
    return c_sigma * r**(2 * sigma) * val


def pressure(y, r):
    epsL = np.sqrt(L0 / r**2)
    epsU = np.exp(y)

    if epsU <= epsL:
        return 0.0

    def f2(xi):
        return (
            (1 - xi * np.exp(-y))**k
            * (xi**2 - L0 / r**2)**(sigma + 1.5)
        )

    val = quad(f2, epsL, epsU, epsabs=1e-12, epsrel=1e-12, limit=200)[0]
    return c_sigma * r**(2 * sigma) * val / (2 * sigma + 3)


# ---------------- Einstein-Vlasov ODE system ----------------

def rhs(r, U):
    m, y = U

    den = 1 - 2 * m / r - Lambda * r**2 / 3

    dr_m = 4 * np.pi * r**2 * rho(y, r)

    dr_y = -(
        4 * np.pi * r * pressure(y, r)
        + m / r**2
        - Lambda * r / 3
    ) / den

    return [dr_m, dr_y]


# ---------------- Initial radius ----------------

R0 = np.sqrt(L0 / np.exp(2 * y0))
rStart = R0

print("R0 =", R0)

# ---------------- Integrate ODEs ----------------

sol = solve_ivp(
    rhs,
    t_span=(rStart, rMax),
    y0=[0.0, y0],
    method="BDF",
    rtol=1e-10,
    atol=1e-12,
    max_step=0.01,
    dense_output=True,
)

if not sol.success:
    print("Integration failed:")
    print(sol.message)

rEnd = sol.t[-1]
print("rEnd =", rEnd)

# Interpolating functions

def msol(r):
    return sol.sol(r)[0]


def ysol(r):
    return sol.sol(r)[1]


# ---------------- Characteristic function gamma and effective potential ----------------

def gamma_func(y, r):
    return y - 0.5 * np.log(L0 / r**2)


def ve(y, r):
    return np.exp(-2 * y) / r**2


def gamma_sol(r):
    return gamma_func(ysol(r), r)


def vsol(r):
    return ve(ysol(r), r)


# ---------------- Plot gamma(r) ----------------

r_grid = np.linspace(rStart, rEnd, 5001)
gamma_vals = np.array([gamma_sol(r) for r in r_grid])

plt.figure()
plt.plot(r_grid, gamma_vals, linewidth=2)
plt.axhline(0, linestyle="--")
plt.xlabel(r"$r$")
plt.ylabel(r"$\gamma(r)$")
plt.title(r"Characteristic function $\gamma(r)$")
plt.grid(True)
plt.show()

# ---------------- Find outer shell boundary R1 ----------------

tol = 1e-16
R1val = rEnd

found = False

for i in range(len(r_grid) - 1):
    g1 = gamma_vals[i]
    g2 = gamma_vals[i + 1]

    if (g1 > tol and g2 <= tol) or (abs(g1) <= tol and g2 <= tol):
        rLeft = r_grid[i]
        rRight = r_grid[i + 1]

        if (rLeft - R0) > tol:
            R1val = brentq(gamma_sol, rLeft, rRight, xtol=1e-14, rtol=1e-14)
            found = True
            break

if not found:
    print(f"Lambda = {Lambda}: non-shell or gamma did not cross zero.")
    R1val = rEnd

print("R1 =", R1val)

# ---------------- Compactness Gamma = 2m/r ----------------

Gamma_grid = np.linspace(R0, R1val, 5001)
Gamma_vals = np.array([2 * msol(r) / r for r in Gamma_grid])

Gamma_max = np.max(Gamma_vals)
r_Gamma_max = Gamma_grid[np.argmax(Gamma_vals)]

print(
    "R0 =", R0,
    " R1 =", R1val,
    " Gamma_max =", Gamma_max,
    " at r =", r_Gamma_max,
    " R1/R0 =", R1val / R0,
    " R1-R0 =", R1val - R0,
)

# ---------------- Density plot ----------------

rho_vals = np.array([rho(ysol(r), r) for r in r_grid])

plt.figure()
plt.plot(r_grid, rho_vals, linewidth=2)
plt.xlabel(r"$r$")
plt.ylabel(r"$\rho(r)$")
plt.title(rf"Density profile, $\Lambda={Lambda}$")
plt.grid(False)
plt.show()

# ---------------- Save density plot as PDF ----------------

plt.figure()
plt.plot(r_grid, rho_vals, linewidth=2)
plt.xlabel(r"$r$")
plt.ylabel(r"$\rho(r)$")
plt.title(rf"Density profile, $\Lambda={Lambda}$")
plt.grid(False)
plt.savefig("density_plot.pdf", bbox_inches="tight")
plt.show()

