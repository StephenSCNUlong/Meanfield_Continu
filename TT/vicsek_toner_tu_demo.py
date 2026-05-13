
"""
Vicsek -> coarse-graining -> Toner-Tu PDE demo
Author: OpenAI
Dependencies: numpy, matplotlib

This script does three things:
1) Simulates a 2D Vicsek model with periodic boundaries.
2) Coarse-grains the last few particle snapshots into rho(x,y), v(x,y).
3) Uses those fields as the initial condition for a simplified compressible Toner-Tu PDE.

Notes
-----
- The PDE here is intentionally minimal:
      d_t rho = -div(rho v) + D_rho lap(rho)
      d_t v   = alpha v - beta |v|^2 v
                - c_s^2 grad(rho)
                - lambda (v·grad) v
                + D_v lap(v)
  It is good for demonstrations and parameter studies.
- For more faithful hydrodynamics, you can add:
  lambda_2 (div v) v, lambda_3 grad |v|^2, density-dependent pressure, noise, etc.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt


# =========================
# Utilities
# =========================
def wrap_periodic(delta: np.ndarray, box_size: float) -> np.ndarray:
    """Map displacement to the minimum-image periodic displacement."""
    return delta - box_size * np.round(delta / box_size)


def smooth_periodic(field: np.ndarray, passes: int = 1) -> np.ndarray:
    """Simple 3x3 periodic box filter, repeated 'passes' times."""
    out = field.copy()
    for _ in range(passes):
        out = (
            out
            + np.roll(out, 1, axis=0) + np.roll(out, -1, axis=0)
            + np.roll(out, 1, axis=1) + np.roll(out, -1, axis=1)
            + np.roll(np.roll(out, 1, axis=0), 1, axis=1)
            + np.roll(np.roll(out, 1, axis=0), -1, axis=1)
            + np.roll(np.roll(out, -1, axis=0), 1, axis=1)
            + np.roll(np.roll(out, -1, axis=0), -1, axis=1)
        ) / 9.0
    return out


def grad_x(field: np.ndarray, dx: float) -> np.ndarray:
    return (np.roll(field, -1, axis=1) - np.roll(field, 1, axis=1)) / (2.0 * dx)


def grad_y(field: np.ndarray, dy: float) -> np.ndarray:
    return (np.roll(field, -1, axis=0) - np.roll(field, 1, axis=0)) / (2.0 * dy)


def laplacian(field: np.ndarray, dx: float, dy: float) -> np.ndarray:
    return (
        (np.roll(field, -1, axis=1) + np.roll(field, 1, axis=1) - 2.0 * field) / dx**2
        + (np.roll(field, -1, axis=0) + np.roll(field, 1, axis=0) - 2.0 * field) / dy**2
    )


# =========================
# 1) Vicsek model
# =========================
def simulate_vicsek(
    N: int = 600,
    L: float = 25.0,
    v0: float = 0.5,
    dt: float = 1.0,
    R: float = 1.0,
    eta: float = 0.25 * np.pi,
    steps: int = 300,
    seed: int = 0,
    keep_last: int = 20,
):
    """
    Simulate the standard metric Vicsek model in 2D with periodic boundary conditions.

    Update rule:
        theta_i(t+dt) = arg(sum_{j in N_i} exp(i theta_j)) + noise
        r_i(t+dt)     = r_i(t) + v0 * (cos theta_i, sin theta_i) * dt
    """
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0.0, L, size=(N, 2))
    theta = rng.uniform(-np.pi, np.pi, size=N)

    order_history = []
    snapshots = []

    for t in range(steps):
        dx = wrap_periodic(pos[:, None, 0] - pos[None, :, 0], L)
        dy = wrap_periodic(pos[:, None, 1] - pos[None, :, 1], L)
        dist2 = dx * dx + dy * dy
        neighbors = dist2 <= R * R

        mean_sin = neighbors @ np.sin(theta)
        mean_cos = neighbors @ np.cos(theta)
        theta = np.arctan2(mean_sin, mean_cos) + rng.uniform(-eta / 2.0, eta / 2.0, size=N)

        pos[:, 0] = (pos[:, 0] + v0 * np.cos(theta) * dt) % L
        pos[:, 1] = (pos[:, 1] + v0 * np.sin(theta) * dt) % L

        phi = np.hypot(np.mean(np.cos(theta)), np.mean(np.sin(theta)))
        order_history.append(phi)

        if t >= steps - keep_last:
            snapshots.append((pos.copy(), theta.copy()))

    return np.asarray(order_history), snapshots


# =========================
# 2) Coarse-graining
# =========================
def coarse_grain_snapshot(
    pos: np.ndarray,
    theta: np.ndarray,
    L: float,
    nx: int = 64,
    ny: int = 64,
    v0: float = 0.5,
):
    """
    Grid coarse-graining for a single particle snapshot.
    Returns:
        rho(y,x), vx(y,x), vy(y,x)
    """
    dx = L / nx
    dy = L / ny
    cell_area = dx * dy

    ix = np.floor(pos[:, 0] / dx).astype(int) % nx
    iy = np.floor(pos[:, 1] / dy).astype(int) % ny

    rho = np.zeros((ny, nx), dtype=float)
    mx = np.zeros_like(rho)
    my = np.zeros_like(rho)

    np.add.at(rho, (iy, ix), 1.0)
    np.add.at(mx, (iy, ix), v0 * np.cos(theta))
    np.add.at(my, (iy, ix), v0 * np.sin(theta))

    rho /= cell_area
    mx /= cell_area
    my /= cell_area

    eps = 1e-12
    vx = mx / np.maximum(rho, eps)
    vy = my / np.maximum(rho, eps)
    return rho, vx, vy


def coarse_grain_average(
    snapshots,
    L: float,
    nx: int = 64,
    ny: int = 64,
    v0: float = 0.5,
    smooth_passes: int = 3,
):
    """
    Time-average the last few Vicsek snapshots, then smooth periodically.
    This is much more stable than coarse-graining a single raw frame.
    """
    rho_acc = np.zeros((ny, nx), dtype=float)
    mx_acc = np.zeros_like(rho_acc)
    my_acc = np.zeros_like(rho_acc)

    for pos, theta in snapshots:
        rho, vx, vy = coarse_grain_snapshot(pos, theta, L=L, nx=nx, ny=ny, v0=v0)
        rho_acc += rho
        mx_acc += rho * vx
        my_acc += rho * vy

    rho = rho_acc / len(snapshots)
    mx = mx_acc / len(snapshots)
    my = my_acc / len(snapshots)

    if smooth_passes > 0:
        rho = smooth_periodic(rho, smooth_passes)
        mx = smooth_periodic(mx, smooth_passes)
        my = smooth_periodic(my, smooth_passes)

    eps = 1e-12
    vx = mx / np.maximum(rho, eps)
    vy = my / np.maximum(rho, eps)
    return rho, vx, vy


# =========================
# 3) Simplified Toner-Tu PDE
# =========================
def simulate_toner_tu(
    rho0: np.ndarray,
    vx0: np.ndarray,
    vy0: np.ndarray,
    L: float = 25.0,
    dt: float = 0.02,
    steps: int = 1200,
    alpha: float = 1.0,
    beta: float = 4.0,
    c_s2: float = 0.15,
    lam: float = 1.0,
    Dv: float = 0.08,
    Drho: float = 0.03,
    rho_floor: float = 1e-3,
    vmax: float = 1.2,
):
    """
    Minimal compressible Toner-Tu-like PDE:
        d_t rho = -div(rho v) + D_rho lap(rho)
        d_t v   = alpha v - beta |v|^2 v
                 - c_s^2 grad(rho)
                 - lambda (v·grad) v
                 + D_v lap(v)

    Explicit Euler time stepping with periodic boundaries.
    """
    rho = rho0.copy()
    vx = vx0.copy()
    vy = vy0.copy()

    ny, nx = rho.shape
    dx = L / nx
    dy = L / ny

    order_history = []
    saved_rho = []
    saved_vx = []
    saved_vy = []

    v_sat = np.sqrt(alpha / beta)
    save_steps = {0, steps // 4, steps // 2, steps - 1}

    for t in range(steps):
        # --- continuity equation ---
        flux_x = rho * vx
        flux_y = rho * vy
        div_flux = grad_x(flux_x, dx) + grad_y(flux_y, dy)
        rho = rho - dt * div_flux + dt * Drho * laplacian(rho, dx, dy)
        rho = np.maximum(rho, rho_floor)

        # --- velocity equation ---
        speed2 = vx * vx + vy * vy
        adv_vx = vx * grad_x(vx, dx) + vy * grad_y(vx, dy)
        adv_vy = vx * grad_x(vy, dx) + vy * grad_y(vy, dy)
        pressure_x = c_s2 * grad_x(rho, dx)
        pressure_y = c_s2 * grad_y(rho, dy)

        vx = vx + dt * (
            alpha * vx
            - beta * speed2 * vx
            - lam * adv_vx
            - pressure_x
            + Dv * laplacian(vx, dx, dy)
        )
        vy = vy + dt * (
            alpha * vy
            - beta * speed2 * vy
            - lam * adv_vy
            - pressure_y
            + Dv * laplacian(vy, dx, dy)
        )

        # speed clip for numerical robustness
        speed = np.sqrt(vx * vx + vy * vy)
        mask = speed > vmax
        if np.any(mask):
            factor = vmax / np.maximum(speed[mask], 1e-12)
            vx[mask] *= factor
            vy[mask] *= factor

        Mx = np.sum(rho * vx)
        My = np.sum(rho * vy)
        phi = np.hypot(Mx, My) / (np.sum(rho) * max(v_sat, 1e-12))
        order_history.append(phi)

        if t in save_steps:
            saved_rho.append(rho.copy())
            saved_vx.append(vx.copy())
            saved_vy.append(vy.copy())

    return np.asarray(order_history), saved_rho, saved_vx, saved_vy


# =========================
# 4) Plotting
# =========================
def plot_pipeline(
    pos_final: np.ndarray,
    theta_final: np.ndarray,
    rho0: np.ndarray,
    vx0: np.ndarray,
    vy0: np.ndarray,
    rho_tt: np.ndarray,
    vx_tt: np.ndarray,
    vy_tt: np.ndarray,
    phi_vicsek: np.ndarray,
    phi_tt: np.ndarray,
    L: float = 25.0,
    out_png: str = "vicsek_toner_tu_demo.png",
):
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), constrained_layout=True)

    # Vicsek particles
    ax = axes[0, 0]
    ax.scatter(
        pos_final[:, 0],
        pos_final[:, 1],
        c=theta_final,
        s=8,
        cmap="twilight",
        vmin=-np.pi,
        vmax=np.pi,
        linewidths=0.0,
        alpha=0.9,
    )
    ax.set_title("Vicsek particles")
    ax.set_xlim(0, L)
    ax.set_ylim(0, L)
    ax.set_aspect("equal")

    # Coarse-grained density
    ax = axes[0, 1]
    im = ax.imshow(rho0, origin="lower", extent=[0, L, 0, L], cmap="viridis")
    ax.set_title("Coarse-grained density")
    fig.colorbar(im, ax=ax, shrink=0.8)

    # Coarse-grained velocity
    ax = axes[0, 2]
    speed0 = np.sqrt(vx0 * vx0 + vy0 * vy0)
    im = ax.imshow(speed0, origin="lower", extent=[0, L, 0, L], cmap="magma")
    ny, nx = rho0.shape
    Y, X = np.mgrid[0:ny, 0:nx]
    skip = max(nx // 16, 1)
    ax.quiver(
        (X[::skip, ::skip] + 0.5) * L / nx,
        (Y[::skip, ::skip] + 0.5) * L / ny,
        vx0[::skip, ::skip],
        vy0[::skip, ::skip],
        color="white",
        scale=12.0,
        width=0.004,
    )
    ax.set_title("Coarse-grained velocity")
    fig.colorbar(im, ax=ax, shrink=0.8)

    # Toner-Tu density
    ax = axes[1, 0]
    im = ax.imshow(rho_tt, origin="lower", extent=[0, L, 0, L], cmap="viridis")
    ax.set_title("Toner-Tu density")
    fig.colorbar(im, ax=ax, shrink=0.8)

    # Toner-Tu velocity
    ax = axes[1, 1]
    speed_tt = np.sqrt(vx_tt * vx_tt + vy_tt * vy_tt)
    im = ax.imshow(speed_tt, origin="lower", extent=[0, L, 0, L], cmap="magma")
    ax.quiver(
        (X[::skip, ::skip] + 0.5) * L / nx,
        (Y[::skip, ::skip] + 0.5) * L / ny,
        vx_tt[::skip, ::skip],
        vy_tt[::skip, ::skip],
        color="white",
        scale=12.0,
        width=0.004,
    )
    ax.set_title("Toner-Tu velocity")
    fig.colorbar(im, ax=ax, shrink=0.8)

    # Order parameter comparison
    ax = axes[1, 2]
    ax.plot(phi_vicsek, label="Vicsek")
    ax.plot(np.linspace(0, len(phi_vicsek), len(phi_tt)), phi_tt, label="Toner-Tu")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Global polarization")
    ax.set_xlabel("Time")
    ax.set_ylabel("Phi")
    ax.legend()

    fig.savefig(out_png, dpi=160)
    plt.close(fig)


# =========================
# 5) Main demo
# =========================
def main():
    # ---------- Particle model ----------
    L = 25.0
    N = 600
    v0 = 0.5
    R = 1.0
    eta = 0.25 * np.pi
    vicsek_steps = 300

    phi_vicsek, snapshots = simulate_vicsek(
        N=N,
        L=L,
        v0=v0,
        dt=1.0,
        R=R,
        eta=eta,
        steps=vicsek_steps,
        seed=0,
        keep_last=20,
    )

    pos_final, theta_final = snapshots[-1]

    # ---------- Coarse-graining ----------
    nx = ny = 64
    rho0, vx0, vy0 = coarse_grain_average(
        snapshots,
        L=L,
        nx=nx,
        ny=ny,
        v0=v0,
        smooth_passes=3,
    )

    # ---------- Toner-Tu PDE ----------
    phi_tt, rho_hist, vx_hist, vy_hist = simulate_toner_tu(
        rho0=rho0,
        vx0=vx0,
        vy0=vy0,
        L=L,
        dt=0.02,
        steps=1200,
        alpha=1.0,
        beta=4.0,   # saturation speed sqrt(alpha/beta)=0.5 ~ particle speed
        c_s2=0.15,
        lam=1.0,
        Dv=0.08,
        Drho=0.03,
        vmax=1.2,
    )

    # ---------- Plot ----------
    plot_pipeline(
        pos_final=pos_final,
        theta_final=theta_final,
        rho0=rho0,
        vx0=vx0,
        vy0=vy0,
        rho_tt=rho_hist[-1],
        vx_tt=vx_hist[-1],
        vy_tt=vy_hist[-1],
        phi_vicsek=phi_vicsek,
        phi_tt=phi_tt,
        L=L,
        out_png="vicsek_toner_tu_demo.png",
    )

    print("Done.")
    print(f"Final Vicsek polarization : {phi_vicsek[-1]:.3f}")
    print(f"Final Toner-Tu polarization: {phi_tt[-1]:.3f}")
    print("Saved figure: vicsek_toner_tu_demo.png")


if __name__ == "__main__":
    main()
