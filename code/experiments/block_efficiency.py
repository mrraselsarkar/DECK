"""Closed-form efficiency of gapped blocks on an AR(1) stream (no data involved).

A window of N raw samples is cut into blocks of u used samples followed by g dropped samples.
For the sample mean of the used samples,
    Var = sigma^2 / (K u)^2 * sum over pairs of used samples of phi^|i-j|,   K = N / (u + g).
Efficiency = Var(mean of all N samples) / Var(mean of the used samples): the share of the
information in the window that the test keeps. DECK sets g = round(1.5 (tau - 1)) with
tau = (1 + phi) / (1 - phi) and u = r_used * g; the paper's design has r_used = 1.
Also printed: the raw window that holds n0 = 1000 and m0 = 400 used samples, and the number of
blocks that the permutation shuffles. Exact double sums in float64 on the GPU."""
import math
import torch

if not torch.cuda.is_available():
    raise SystemExit("CUDA GPU required (gpu-compute rule)")
DEV = torch.device("cuda")


def var_mean(idx, phi):
    """Variance (sigma^2 = 1) of the mean of the samples at integer positions idx."""
    i = torch.as_tensor(idx, dtype=torch.float64, device=DEV)
    return float((phi ** (i[:, None] - i[None, :]).abs()).sum() / i.numel() ** 2)


N = 6000
print(f"{'phi':>5s}{'gap g':>7s} | " + "".join(f"{'r_used=' + str(r):>11s}" for r in (1, 2, 3, 4, 6)) + "   (efficiency)")
rows = {}
for phi in (0.5, 0.7, 0.8, 0.9, 0.95):
    tau = (1 + phi) / (1 - phi)
    g = int(math.floor(1.5 * (tau - 1) + 0.5))
    full = var_mean(list(range(N)), phi)
    eff = []
    for r in (1, 2, 3, 4, 6):
        u = r * g
        idx = [k * (u + g) + j for k in range(N // (u + g)) for j in range(u)]
        eff.append(full / var_mean(idx, phi))
    rows[phi] = (g, eff)
    print(f"{phi:5.2f}{g:7d} | " + "".join(f"{e:11.3f}" for e in eff))

print("\nRaw window lengths that hold n0 = 1000 and m0 = 400 used samples, and blocks (reference + current):")
print(f"{'phi':>5s}{'gap g':>7s} | " + "".join(f"{'r_used=' + str(r):>20s}" for r in (1, 2, 3, 4, 6)))
for phi, (g, _) in rows.items():
    cells = []
    for r in (1, 2, 3, 4, 6):
        u, b = r * g, (r + 1) * g
        kC, kR = math.ceil(400 / u), math.ceil(1000 / u)
        cells.append(f"{kR * b}+{kC * b} ({kR}+{kC})")
    print(f"{phi:5.2f}{g:7d} | " + "".join(f"{c:>20s}" for c in cells))

# LaTeX table for the supplement (paper/tables/tab_eff.tex): efficiency by phi and used part
import os
TAB = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "paper", "tables")
lines = [f"{phi:g} & {g} & " + " & ".join(f"{e:.2f}" for e in eff[:4]) + " \\\\" for phi, (g, eff) in rows.items()]
head = ("\\begin{tabular}{@{}cc>{\\columncolor{deckABody}}c>{\\columncolor{deckABody}}c>{\\columncolor{deckABody}}c"
        ">{\\columncolor{deckABody}}c@{}}\n\\toprule\n"
        "$\\phi$ & $g$ & $u=g$ & $u=2g$ & $u=3g$ & $u=4g$\\\\\n\\midrule\n")
with open(os.path.join(TAB, "tab_eff.tex"), "w", encoding="utf-8") as f:
    f.write(head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
print("wrote tab_eff.tex")
