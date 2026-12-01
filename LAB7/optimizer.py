"""
Rdzeń obliczeniowy dla zadania 7: Hill Climbing oraz Symulowane Wyżarzanie (Simulated Annealing).

Zawiera:
- parser dowolnych wzorów funkcji jednej zmiennej x oparty na bibliotece SymPy,
- generator kroków algorytmu Hill Climbing (przeszukiwanie lokalne),
- generator kroków algorytmu Symulowanego Wyżarzania (przeszukiwanie globalne)
  z wyborem strategii ochładzania (geometryczna, liniowa).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Generator, Literal, Optional, Tuple

import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

ExtremumType = Literal["min", "max"]
CoolingStrategy = Literal["geometric", "linear"]

_X_SYMBOL = sp.Symbol("x", real=True)
_TRANSFORMATIONS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)
_LOCAL_DICT = {
    "x": _X_SYMBOL,
    "pi": sp.pi,
    "e": sp.E,
    "E": sp.E,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    "exp": sp.exp,
    "log": sp.log,
    "ln": sp.log,
    "sqrt": sp.sqrt,
    "abs": sp.Abs,
}


@dataclass(frozen=True)
class StepState:
    """Stan pojedynczego kroku algorytmu optymalizacji."""

    step: int
    x_curr: float
    y_curr: float
    x_best: float
    y_best: float
    x_cand: Optional[float] = None
    y_cand: Optional[float] = None
    temperature: Optional[float] = None
    accepted: bool = True
    finished: bool = False
    message: str = ""


def parse_function(formula: str) -> Tuple[Callable[[np.ndarray | float], np.ndarray | float], str]:
    """
    Parsuje tekstowy wzór funkcji zmiennej x przy użyciu SymPy.

    Akceptuje zapisy typu:
    - "y = x^2 - 10*cos(2*pi*x) + x/5"
    - "f(x) = x^2 + 3x - 1"
    - "x^2 - 10*cos(2*pi*x) + x/5"
    """
    text = formula.strip()
    if not text:
        raise ValueError("Wzór funkcji nie może być pusty.")

    if "=" in text:
        lhs, rhs = text.split("=", 1)
        if not rhs.strip():
            raise ValueError("Brak wyrażenia po znaku '='.")
        if lhs.strip() not in ("y", "f(x)", "f"):
            raise ValueError(f"Nieobsługiwana lewa strona równania: '{lhs.strip()}'. Użyj 'y = ...' lub 'f(x) = ...'.")
        text = rhs.strip()

    try:
        expr = parse_expr(
            text,
            local_dict=_LOCAL_DICT,
            transformations=_TRANSFORMATIONS,
            evaluate=True,
        )
    except Exception as exc:
        raise ValueError(f"Nie udało się sparsować wzoru funkcji: {exc}") from exc

    free_symbols = expr.free_symbols
    if not free_symbols.issubset({_X_SYMBOL}):
        unknown = ", ".join(sorted(str(s) for s in free_symbols - {_X_SYMBOL}))
        raise ValueError(f"Wzór może zawierać tylko zmienną 'x'. Nieznane symbole: {unknown}")

    raw_fn = sp.lambdify(_X_SYMBOL, expr, modules=["numpy"])

    def evaluated_fn(x_val: np.ndarray | float) -> np.ndarray | float:
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            res = raw_fn(x_val)
        if np.ndim(x_val) == 0:
            val = float(np.real(res))
            return val
        arr = np.asarray(res, dtype=np.float64)
        if arr.shape == ():
            arr = np.full_like(np.asarray(x_val, dtype=np.float64), float(arr))
        return arr

    return evaluated_fn, str(expr)


def _is_better(candidate_y: float, reference_y: float, extremum: ExtremumType) -> bool:
    if extremum == "min":
        return candidate_y < reference_y
    return candidate_y > reference_y


def _clamp(val: float, low: float, high: float) -> float:
    return max(low, min(high, val))


def hill_climbing(
    func: Callable[[float], float],
    x_min: float,
    x_max: float,
    extremum: ExtremumType = "min",
    x_start: Optional[float] = None,
    step_size: float = 0.05,
    max_steps: int = 300,
    seed: Optional[int] = None,
) -> Generator[StepState, None, None]:
    """
    Generator kroków lokalnego algorytmu Hill Climbing.

    W każdym kroku sprawdza sąsiadów (x - step_size) oraz (x + step_size)
    w obrębie dziedziny [x_min, x_max] i przechodzi do lepszego sąsiada.
    Zatrzymuje się w optimum lokalnym.
    """
    if x_min >= x_max:
        raise ValueError("Dolna granica dziedziny musi być mniejsza od górnej.")
    if step_size <= 0:
        raise ValueError("Rozmiar kroku musi być dodatni.")

    rng = np.random.default_rng(seed)
    x_curr = float(rng.uniform(x_min, x_max)) if x_start is None else _clamp(float(x_start), x_min, x_max)
    y_curr = float(func(x_curr))

    yield StepState(
        step=0,
        x_curr=x_curr,
        y_curr=y_curr,
        x_best=x_curr,
        y_best=y_curr,
        accepted=True,
        finished=False,
        message=f"Start w x = {x_curr:.4f}, y = {y_curr:.4f}",
    )

    for step in range(1, max_steps + 1):
        neighbors = []
        for cand_x in (_clamp(x_curr - step_size, x_min, x_max), _clamp(x_curr + step_size, x_min, x_max)):
            if abs(cand_x - x_curr) < 1e-12:
                continue
            cand_y = float(func(cand_x))
            if math.isfinite(cand_y):
                neighbors.append((cand_x, cand_y))

        if not neighbors:
            yield StepState(
                step=step,
                x_curr=x_curr,
                y_curr=y_curr,
                x_best=x_curr,
                y_best=y_curr,
                finished=True,
                message="Brak poprawnych sąsiadów w dziedzinie.",
            )
            return

        best_cand_x, best_cand_y = (
            min(neighbors, key=lambda p: p[1])
            if extremum == "min"
            else max(neighbors, key=lambda p: p[1])
        )

        if _is_better(best_cand_y, y_curr, extremum):
            x_curr, y_curr = best_cand_x, best_cand_y
            yield StepState(
                step=step,
                x_curr=x_curr,
                y_curr=y_curr,
                x_best=x_curr,
                y_best=y_curr,
                x_cand=best_cand_x,
                y_cand=best_cand_y,
                accepted=True,
                finished=False,
                message=f"Krok {step}: poprawa -> x = {x_curr:.4f}, y = {y_curr:.4f}",
            )
        else:
            yield StepState(
                step=step,
                x_curr=x_curr,
                y_curr=y_curr,
                x_best=x_curr,
                y_best=y_curr,
                x_cand=best_cand_x,
                y_cand=best_cand_y,
                accepted=False,
                finished=True,
                message=f"Osiągnięto optimum lokalne w x = {x_curr:.4f}, y = {y_curr:.4f}",
            )
            return

    yield StepState(
        step=max_steps,
        x_curr=x_curr,
        y_curr=y_curr,
        x_best=x_curr,
        y_best=y_curr,
        finished=True,
        message=f"Osiągnięto limit kroków ({max_steps}).",
    )


def simulated_annealing(
    func: Callable[[float], float],
    x_min: float,
    x_max: float,
    extremum: ExtremumType = "min",
    cooling: CoolingStrategy = "geometric",
    x_start: Optional[float] = None,
    t_start: float = 20.0,
    t_min: float = 1e-4,
    alpha: float = 0.98,
    max_steps: int = 300,
    seed: Optional[int] = None,
) -> Generator[StepState, None, None]:
    """
    Generator kroków algorytmu Symulowanego Wyżarzania (Simulated Annealing).

    W wyższych temperaturach dopuszcza dalsze skoki w dziedzinie oraz akceptację
    gorszych rozwiązań z prawdopodobieństwem exp(-delta / T). Gdy T -> 0,
    algorytm zachowuje się jak lokalny Hill Climbing.
    """
    if x_min >= x_max:
        raise ValueError("Dolna granica dziedziny musi być mniejsza od górnej.")
    if t_start <= 0:
        raise ValueError("Temperatura początkowa T0 musi być dodatnia.")
    if cooling == "geometric" and not (0.0 < alpha < 1.0):
        raise ValueError("Współczynnik ochładzania alpha musi należeć do (0, 1).")

    rng = np.random.default_rng(seed)
    domain_span = x_max - x_min

    x_curr = float(rng.uniform(x_min, x_max)) if x_start is None else _clamp(float(x_start), x_min, x_max)
    y_curr = float(func(x_curr))
    x_best, y_best = x_curr, y_curr
    temp = float(t_start)
    linear_delta = t_start / max(1, max_steps)

    yield StepState(
        step=0,
        x_curr=x_curr,
        y_curr=y_curr,
        x_best=x_best,
        y_best=y_best,
        temperature=temp,
        accepted=True,
        finished=False,
        message=f"Start w x = {x_curr:.4f}, y = {y_curr:.4f} (T = {temp:.3f})",
    )

    for step in range(1, max_steps + 1):
        # Promień sąsiedztwa maleje wraz z temperaturą: od eksploracji globalnej do lokalnej.
        temp_ratio = max(0.02, min(1.0, temp / t_start))
        sigma = 0.35 * domain_span * temp_ratio
        x_cand = _clamp(x_curr + float(rng.normal(0.0, sigma)), x_min, x_max)
        y_cand = float(func(x_cand))

        if not math.isfinite(y_cand):
            continue

        # Dla minimum: delta > 0 oznacza pogorszenie; dla maksimum odwrotnie.
        delta = (y_cand - y_curr) if extremum == "min" else (y_curr - y_cand)

        if delta <= 0:
            accepted = True
        elif temp > 0:
            prob = math.exp(-delta / temp)
            accepted = bool(rng.random() < prob)
        else:
            accepted = False

        if accepted:
            x_curr, y_curr = x_cand, y_cand
            if _is_better(y_curr, y_best, extremum):
                x_best, y_best = x_curr, y_curr

        if cooling == "geometric":
            temp = temp * alpha
            if temp < t_min:
                temp = 0.0
        elif cooling == "linear":
            temp = max(0.0, temp - linear_delta)
        else:
            raise ValueError(f"Nieznana strategia ochładzania: {cooling}")

        status_txt = "zaakceptowano" if accepted else "odrzucono"
        is_last = step == max_steps or (cooling == "geometric" and temp == 0.0 and step >= 20)

        yield StepState(
            step=step,
            x_curr=x_curr,
            y_curr=y_curr,
            x_best=x_best,
            y_best=y_best,
            x_cand=x_cand,
            y_cand=y_cand,
            temperature=temp,
            accepted=accepted,
            finished=is_last,
            message=(
                f"Krok {step}: kandydat x={x_cand:.4f} ({status_txt}), "
                f"T={temp:.4f}, optimum={y_best:.4f}"
            ),
        )

        if is_last:
            return
