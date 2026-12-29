"""Reproduce the 2 x 2 quadratic Muon example in section 5 using only NumPy."""

import argparse
from math import sqrt
from pathlib import Path

import numpy as np


TARGET = np.array([[2.0, -1.0], [1.0, 1.0]])
DELTA = 0.5 * np.sum(TARGET**2)
C = 1.25  # Common spectral norm bound for the two directions.
BUDGETS = [2**k for k in range(6, 15)]


def polar(g):
    """Use the compact SVD, excluding the null space even at g = 0."""
    u, s, vh = np.linalg.svd(g, full_matrices=False)
    keep = s > max(g.shape) * np.finfo(s.dtype).eps * s[0]
    return u[:, keep] @ vh[keep, :]


def ns5(g):
    """Five quintic Newton-Schulz iterations, with NS(0) = 0."""
    norm = sqrt(np.sum(g * g))
    if norm == 0:
        return np.zeros_like(g)
    x = g / norm
    # Fix the reduction order of the small products across BLAS backends.
    for _ in range(5):
        b = np.einsum("ik,jk->ij", x, x)
        p = -4.7750 * b + 2.0315 * np.einsum("ik,kj->ij", b, b)
        x = 3.4445 * x + np.einsum("ik,kj->ij", p, x)
    return x


def step_size(steps):
    # Corollary 3.1 with L = 2 and Delta_0 = ||TARGET||_F^2 / 2.
    return sqrt(DELTA / steps) / C


def simulate(steps, direction):
    """Minimize 0.5 * ||W - TARGET||_F^2 with full gradients and no momentum."""
    eta = step_size(steps)
    path = np.zeros((steps + 1, *TARGET.shape))
    for t in range(steps):
        gradient = path[t] - TARGET
        path[t + 1] = path[t] - eta * direction(gradient)
    return path


def metrics(path):
    gradients = path - TARGET
    values = 0.5 * np.sum(gradients**2, axis=(1, 2))
    # G_T uses the T points before their updates, excluding W_T.
    avg_grad = np.linalg.norm(gradients[:-1], ord="nuc", axis=(1, 2)).mean()
    return values, avg_grad


def compare_step(w, eta):
    """Replay both updates at the same point for the one-step comparison in §5.4."""
    u, _, vh = np.linalg.svd(TARGET)
    g = w - TARGET
    print(f"Residual coordinates: {np.diag(u.T @ (-g) @ vh.T)}")
    print(f"Starting f = {0.5 * np.sum(g**2):.8g}")
    print("method   |dx|/eta   |dy|/eta   linear decrease   quadratic term   next f")
    for name, direction in (("ideal", polar), ("NS5", ns5)):
        o = direction(g)
        dx, dy = np.abs(np.diag(u.T @ o @ vh.T))
        linear = eta * np.sum(g * o)
        quadratic = 0.5 * eta**2 * np.sum(o**2)
        next_f = 0.5 * np.sum((g - eta * o)**2)
        print(f"{name:5}  {dx:9.6f}  {dy:9.6f}  {linear:16.8g}  "
              f"{quadratic:15.8g}  {next_f:.8g}")


def write_trace(output, paths):
    """Project residuals onto the two singular directions of the target."""
    u, _, vh = np.linalg.svd(TARGET)
    columns = [np.arange(len(paths[0]))]
    for path in paths:
        residual = u.T @ (TARGET - path) @ vh.T
        values, _ = metrics(path)
        columns.extend([residual[:, 0, 0], residual[:, 1, 1], values])
    np.savetxt(output / "quadratic_trace.dat", np.column_stack(columns),
               header="t xIdeal yIdeal fIdeal xNS yNS fNS", comments="", fmt="%.12g")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parents[2] / "report" / "data")
    output = parser.parse_args().output_dir
    output.mkdir(parents=True, exist_ok=True)

    print("Exact minimum: f(A) = 0 at\n", TARGET)
    print("     T    method       eta         G_T          f_T       min f    best t")
    rows = []
    for steps in BUDGETS:
        paths = [simulate(steps, polar), simulate(steps, ns5)]
        if steps == 64:
            write_trace(output, paths)
        eta = step_size(steps)
        row = [steps, eta]
        for name, path in zip(("ideal", "NS5"), paths):
            values, avg = metrics(path)
            best = int(values.argmin())
            row.extend([avg, values[-1], values[best]])
            print(f"{steps:6d} {name:>9} {eta:9.6f} {avg:11.7f} "
                  f"{values[-1]:12.5g} {values[best]:11.5g} {best:9d}")
            if steps == BUDGETS[-1]:
                print(f"{name} W_T =\n{path[-1]}\n{name} W_best =\n{path[best]}")
                if name == "NS5" and best > 0:
                    print(f"One-step comparison from NS5 at t = {best - 1}")
                    compare_step(path[best - 1], eta)
                    if best < steps:
                        print(f"NS5 f at t = {best + 1}: {values[best + 1]:.8g}")
        rows.append(row)
    np.savetxt(output / "quadratic_rates.dat", rows,
               header="T eta avgIdeal finalIdeal bestIdeal avgNS finalNS bestNS",
               comments="", fmt="%.12g")


if __name__ == "__main__":
    main()
