#!/usr/bin/env python3
"""
LAB 10 - Implementacja i nauka perceptronu (reguła perceptronu).

Dane uczące: 8 próbek w przestrzeni (x1, x2) z dwiema klasami y in {-1, 1}.
Wektory wejściowe w postaci p = [1, x1, x2] (bias jako x0 = 1),
wagi w = [w0, w1, w2].
Funkcja aktywacji: progowa bipolarna f(s) = 1 dla s >= 0, -1 dla s < 0.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image


# Dane uczące z tabeli (x1, x2, y)
TRAINING_DATA = [
    (-3.0, -4.0, -1),
    (-2.0, 1.0, -1),
    (0.0, 1.0, -1),
    (2.0, 2.0, -1),
    (-2.0, -4.0, 1),
    (0.0, -2.0, 1),
    (2.0, 1.0, 1),
    (3.0, -4.0, 1),
]


def bipolar_step(s: float) -> int:
    """Bipolarna funkcja progowa: 1 dla s >= 0, -1 dla s < 0."""
    return 1 if s >= 0.0 else -1


def build_dataset() -> tuple[np.ndarray, np.ndarray]:
    """Buduje macierz wektorów p_i = [1, x1, x2] oraz wektor celów t_i = y."""
    p_vectors = np.array([[1.0, x1, x2] for x1, x2, _ in TRAINING_DATA], dtype=float)
    t_targets = np.array([y for _, _, y in TRAINING_DATA], dtype=int)
    return p_vectors, t_targets


def plot_decision_boundary(
    ax: plt.Axes,
    p_vectors: np.ndarray,
    t_targets: np.ndarray,
    weights: np.ndarray,
    title: str,
    highlight_idx: int | None = None,
) -> None:
    """Rysuje punkty (x1, x2) oraz prostą separującą w0 + w1*x1 + w2*x2 = 0."""
    x1_min, x1_max = -4.5, 4.5
    x2_min, x2_max = -5.5, 3.5

    # Tło pokazujące obszary decyzyjne
    xx1, xx2 = np.meshgrid(
        np.linspace(x1_min, x1_max, 200),
        np.linspace(x2_min, x2_max, 200),
    )
    zz = weights[0] + weights[1] * xx1 + weights[2] * xx2
    ax.contourf(
        xx1,
        xx2,
        np.where(zz >= 0, 1, -1),
        levels=[-1.5, 0.0, 1.5],
        colors=["#ffd6d6", "#d6ebff"],
        alpha=0.45,
    )

    # Punkty obu klas
    mask_neg = t_targets == -1
    mask_pos = t_targets == 1

    ax.scatter(
        p_vectors[mask_neg, 1],
        p_vectors[mask_neg, 2],
        c="#d62728",
        marker="o",
        s=90,
        edgecolors="black",
        linewidths=1.0,
        label="Klasa -1",
        zorder=4,
    )
    ax.scatter(
        p_vectors[mask_pos, 1],
        p_vectors[mask_pos, 2],
        c="#1f77b4",
        marker="s",
        s=90,
        edgecolors="black",
        linewidths=1.0,
        label="Klasa +1",
        zorder=4,
    )

    # Wyróżnienie próbki, która spowodowała aktualizację wag
    if highlight_idx is not None:
        ax.scatter(
            [p_vectors[highlight_idx, 1]],
            [p_vectors[highlight_idx, 2]],
            s=220,
            facecolors="none",
            edgecolors="#ff7f0e",
            linewidths=2.5,
            label="Próbka korygująca",
            zorder=5,
        )

    # Prosta separująca: w0 + w1*x1 + w2*x2 = 0
    w0, w1, w2 = weights
    x_vals = np.linspace(x1_min, x1_max, 200)
    if abs(w2) > 1e-9:
        y_vals = -(w0 + w1 * x_vals) / w2
        ax.plot(x_vals, y_vals, "k-", linewidth=2.0, label="Granica decyzyjna", zorder=3)
        line_eq = f"x2 = {-w1 / w2:.2f}*x1 + {-w0 / w2:.2f}"
    elif abs(w1) > 1e-9:
        x_line = -w0 / w1
        ax.axvline(x=x_line, color="k", linewidth=2.0, label="Granica decyzyjna", zorder=3)
        line_eq = f"x1 = {-w0 / w1:.2f}"
    else:
        line_eq = "brak prostej (w1=w2=0)"

    ax.axhline(0, color="gray", linewidth=0.6, linestyle="--", alpha=0.6)
    ax.axvline(0, color="gray", linewidth=0.6, linestyle="--", alpha=0.6)
    ax.set_xlim(x1_min, x1_max)
    ax.set_ylim(x2_min, x2_max)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.set_title(
        f"{title}\nw = [{w0:.2f}, {w1:.2f}, {w2:.2f}] | {line_eq}",
        fontsize=9.5,
    )


def save_step_plot(
    output_path: Path,
    p_vectors: np.ndarray,
    t_targets: np.ndarray,
    weights: np.ndarray,
    title: str,
    highlight_idx: int | None = None,
) -> None:
    """Zapisuje pojedynczy wykres kroku uczenia do pliku PNG."""
    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=130)
    plot_decision_boundary(ax, p_vectors, t_targets, weights, title, highlight_idx)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def save_summary_grid(
    output_path: Path,
    history: list[dict],
    p_vectors: np.ndarray,
    t_targets: np.ndarray,
) -> None:
    """Tworzy zbiorczy wykres z wybranymi krokami uczenia."""
    if len(history) <= 9:
        selected = history
    else:
        indices = np.linspace(0, len(history) - 1, 9, dtype=int)
        selected = [history[i] for i in indices]

    n = len(selected)
    cols = min(3, n)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.4 * rows), dpi=130)
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, state in enumerate(selected):
        plot_decision_boundary(
            axes_flat[idx],
            p_vectors,
            t_targets,
            state["weights"],
            state["title"],
            state["highlight_idx"],
        )
        if idx == 0:
            axes_flat[idx].legend(loc="upper left", fontsize=7.5, framealpha=0.9)

    for idx in range(n, len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.suptitle("Przebieg nauki perceptronu (obrót i przesunięcia prostej)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path)
    plt.close(fig)


def save_gif(plot_paths: list[Path], gif_path: Path, duration_ms: int = 650) -> None:
    """Łączy wygenerowane wykresy kroków w animację GIF."""
    if not plot_paths:
        return
    frames = [Image.open(p).convert("RGB") for p in plot_paths]
    # Wydłuż czas wyświetlania ostatniej klatki
    durations = [duration_ms] * (len(frames) - 1) + [duration_ms * 3]
    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
    )


def train_perceptron(
    learning_rate: float = 0.5,
    max_iter: int = 1000,
    seed: int | None = 42,
    output_dir: Path = Path(__file__).resolve().parent,
) -> tuple[np.ndarray, int, bool]:
    """Trenuje perceptron z tasowaniem danych pomiędzy epokami."""
    rng = np.random.default_rng(seed)
    p_vectors, t_targets = build_dataset()
    n_samples = len(p_vectors)

    # Inicjalizacja wag: w = [w0 (bias), w1, w2]
    weights = rng.uniform(-1.0, 1.0, size=3)

    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    # Wyczyść poprzednie wykresy kroków
    for old_file in plots_dir.glob("step_*.png"):
        old_file.unlink()

    history: list[dict] = []
    step_paths: list[Path] = []

    print(f"Początkowe wagi w = [{weights[0]:.4f}, {weights[1]:.4f}, {weights[2]:.4f}]")

    init_path = plots_dir / "step_000.png"
    init_title = "Stan początkowy (przed nauką)"
    save_step_plot(init_path, p_vectors, t_targets, weights.copy(), init_title, None)
    step_paths.append(init_path)
    history.append({"weights": weights.copy(), "title": init_title, "highlight_idx": None})

    update_count = 0
    converged = False
    epoch = 0

    for epoch in range(1, max_iter + 1):
        # Przemieszanie kolejności danych uczących przed każdą iteracją (epoką)
        shuffled_indices = rng.permutation(n_samples)
        errors_in_epoch = 0

        for idx in shuffled_indices:
            p_i = p_vectors[idx]
            t_i = t_targets[idx]

            net = float(np.dot(weights, p_i))
            y_pred = bipolar_step(net)

            if y_pred != t_i:
                errors_in_epoch += 1
                error = t_i - y_pred  # -2 lub +2
                weights = weights + learning_rate * error * p_i
                update_count += 1

                step_title = f"Epoka {epoch}, korekta #{update_count} (próbka p{idx + 1})"
                step_path = plots_dir / f"step_{update_count:03d}.png"
                save_step_plot(
                    step_path,
                    p_vectors,
                    t_targets,
                    weights.copy(),
                    step_title,
                    highlight_idx=int(idx),
                )
                step_paths.append(step_path)
                history.append(
                    {
                        "weights": weights.copy(),
                        "title": step_title,
                        "highlight_idx": int(idx),
                    }
                )
                print(
                    f"[Epoka {epoch:3d} | Korekta {update_count:3d}] "
                    f"p{idx + 1}={p_i.tolist()}, t={t_i:+d}, y={y_pred:+d} -> "
                    f"w=[{weights[0]:.4f}, {weights[1]:.4f}, {weights[2]:.4f}]"
                )

        if errors_in_epoch == 0:
            converged = True
            print(f"\nSukces! Wszystkie {n_samples} próbek sklasyfikowano poprawnie w epoce {epoch}.")
            break

    if not converged:
        print(f"\nOsiągnięto limit iteracji ({max_iter}) bez pełnej zbieżności.")

    # Zapisz wykres końcowy, siatkę podsumowującą oraz animację GIF
    final_title = f"Wynik końcowy (epoka {epoch}, korekt: {update_count})"
    save_step_plot(
        output_dir / "final_decision_boundary.png",
        p_vectors,
        t_targets,
        weights.copy(),
        final_title,
        highlight_idx=None,
    )
    save_summary_grid(output_dir / "perceptron_steps.png", history, p_vectors, t_targets)
    save_gif(step_paths, output_dir / "perceptron_learning.gif")

    # Weryfikacja końcowa na wszystkich próbkach
    print("\nWeryfikacja klasyfikacji wszystkich próbek:")
    print(f"{'Próbka':<8} {'p = [1, x1, x2]':<20} {'Cel t':>6} {'Wyjście y':>10} {'OK?':>6}")
    print("-" * 56)
    for i, (p_i, t_i) in enumerate(zip(p_vectors, t_targets), start=1):
        y_pred = bipolar_step(float(np.dot(weights, p_i)))
        ok = "TAK" if y_pred == t_i else "NIE"
        print(f"p{i:<7} {str([int(v) for v in p_i]):<20} {t_i:>+6d} {y_pred:>+10d} {ok:>6}")

    return weights, epoch, converged


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LAB10 - Perceptron (reguła perceptronu)")
    parser.add_argument("--lr", type=float, default=0.5, help="Współczynnik uczenia (domyślnie: 0.5)")
    parser.add_argument("--max-iter", type=int, default=1000, help="Maksymalna liczba epok (domyślnie: 1000)")
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Ziarno generatora losowego (domyślnie: 42; podaj -1 dla losowego)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    seed_val = None if args.seed == -1 else args.seed
    train_perceptron(learning_rate=args.lr, max_iter=args.max_iter, seed=seed_val)
