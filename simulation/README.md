# Muon on a matrix quadratic

How much does a five-step Newton–Schulz approximation change a Muon update? This experiment compares it with an SVD-based update on a problem whose exact solution is known.

[Project overview](../README.md) · [Source](simulate_quadratic.py)

## Run

From `simulation/`, run the following commands on a CPU.

```bash
python -m pip install numpy
python simulate_quadratic.py --output-dir output
```

The script creates `output/` and replaces the two data files on each run. Set `--output-dir` explicitly to keep the files in your checkout. Without the flag, the script writes to `../../report/data/` relative to the script, the location used by the companion LaTeX report.

## Experiment

The objective has a unique minimizer at $W = A$, with $f(A) = 0$.

$$
f(W) = \frac{1}{2}\lVert W - A \rVert_F^2,
\qquad
A = \begin{bmatrix} 2 & -1 \\ 1 & 1 \end{bmatrix}.
$$

Each run starts at $W_0 = 0$ with $f(W_0) = 3.5$. Both methods use the full gradient $G = W - A$, zero momentum, and zero weight decay.

- **Ideal** computes the polar factor $UV^\top$ from the compact SVD of $G$, excluding zero singular values.
- **NS5** normalizes $G$ by its Frobenius norm and applies five quintic Newton–Schulz iterations. A zero gradient gives a zero update.

For each budget $T = 2^6, 2^7, \ldots, 2^{14}$, the script restarts both methods and holds the step size fixed at $\eta = \sqrt{3.5/T}/1.25$.

## Read the results

| File | Rows | Contents |
| --- | ---: | --- |
| `quadratic_trace.dat` | 65 | Initial state and 64 updates. The `x` and `y` columns project the residual $A - W$ onto the singular directions of $A$. The `f` columns give the objective. |
| `quadratic_rates.dat` | 9 | One row per budget, with the step size and three convergence metrics for each method. |

Both files are whitespace-delimited with a header. The suffixes `Ideal` and `NS` identify the two methods. Each metric has one of three prefixes.

| Prefix | Meaning |
| --- | --- |
| `avg` | Mean nuclear norm of the gradient at iterates 0 through $T-1$ |
| `final` | Objective after update $T$ |
| `best` | Lowest objective among iterates 0 through $T$, including the initial state |

For example, at 64 steps, NS5 reaches a best objective of about `0.00410` at step 40 and ends at `0.01613`. The difference shows why the script reports both the best and final iterates.

For the largest budget, the script also replays both directions from the point immediately before the best NS5 iterate. It prints the linear decrease, quadratic term, and next objective without changing either trajectory.
