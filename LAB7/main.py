"""
Aplikacja GUI (Tkinter + Matplotlib) do wizualizacji poszukiwania ekstremum funkcji
za pomocą algorytmów Hill Climbing oraz Symulowanego Wyżarzania (Simulated Annealing).
"""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk
from typing import Generator, List, Optional

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import numpy as np

from optimizer import StepState, hill_climbing, parse_function, simulated_annealing

PRESETS = {
    "Rastrigin + x/5 (domyślna)": ("y = x^2 - 10*cos(2*pi*x) + x/5", "-5", "5"),
    "Wielomian z sinusem": ("y = 0.2*x^2 + 2*sin(3*x) - 0.5*cos(7*x)", "-5", "5"),
    "Dwie studnie potencjału": ("y = x^4 - 6*x^2 + x", "-3.5", "3.5"),
    "Funkcja Schwefela 1D": ("y = -x*sin(sqrt(abs(x)))", "-500", "500"),
}


class ExtremumApp:
    """Główne okno aplikacji do animacji algorytmów optymalizacji 1D."""

    def __init__(self, master: tk.Tk) -> None:
        self.master = master
        self.master.title("SI LAB7 – Hill Climbing & Symulowane Wyżarzanie")
        self.master.geometry("1220x760")
        self.master.minsize(1020, 660)

        self.generator: Optional[Generator[StepState, None, None]] = None
        self.running = False
        self.paused = False
        self.after_id: Optional[str] = None

        self.func = None
        self.expr_str = ""
        self.x_min = -5.0
        self.x_max = 5.0

        self.steps_hist: List[int] = []
        self.x_hist: List[float] = []
        self.y_curr_hist: List[float] = []
        self.y_best_hist: List[float] = []
        self.temp_hist: List[float] = []

        self._build_ui()
        self._on_algo_change()
        self.plot_function_only()

    def _build_ui(self) -> None:
        left = ttk.Frame(self.master, padding=10)
        left.pack(side=tk.LEFT, fill=tk.Y)

        # Presety
        ttk.Label(left, text="Przykładowa funkcja:", font=("TkDefaultFont", 9, "bold")).pack(anchor=tk.W)
        self.preset_var = tk.StringVar(value="Rastrigin + x/5 (domyślna)")
        preset_cb = ttk.Combobox(
            left,
            textvariable=self.preset_var,
            values=list(PRESETS.keys()),
            state="readonly",
            width=34,
        )
        preset_cb.pack(fill=tk.X, pady=(2, 8))
        preset_cb.bind("<<ComboboxSelected>>", self._apply_preset)

        # Wzór funkcji
        ttk.Label(left, text="Wzór funkcji (zmienna x):", font=("TkDefaultFont", 9, "bold")).pack(anchor=tk.W)
        self.formula_var = tk.StringVar(value="y = x^2 - 10*cos(2*pi*x) + x/5")
        ttk.Entry(left, textvariable=self.formula_var, width=36).pack(fill=tk.X, pady=(2, 8))

        # Dziedzina
        dom_frame = ttk.LabelFrame(left, text="Dziedzina [x_min, x_max]", padding=6)
        dom_frame.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(dom_frame, text="x_min:").grid(row=0, column=0, sticky=tk.W)
        self.xmin_var = tk.StringVar(value="-5")
        ttk.Entry(dom_frame, textvariable=self.xmin_var, width=10).grid(row=0, column=1, padx=4)
        ttk.Label(dom_frame, text="x_max:").grid(row=0, column=2, sticky=tk.W, padx=(6, 0))
        self.xmax_var = tk.StringVar(value="5")
        ttk.Entry(dom_frame, textvariable=self.xmax_var, width=10).grid(row=0, column=3, padx=4)

        # Rodzaj ekstremum
        ext_frame = ttk.LabelFrame(left, text="Szukane ekstremum", padding=6)
        ext_frame.pack(fill=tk.X, pady=(0, 8))
        self.extremum_var = tk.StringVar(value="min")
        ttk.Radiobutton(ext_frame, text="Minimum", variable=self.extremum_var, value="min").pack(
            side=tk.LEFT, padx=(0, 14)
        )
        ttk.Radiobutton(ext_frame, text="Maksimum", variable=self.extremum_var, value="max").pack(side=tk.LEFT)

        # Algorytm
        algo_frame = ttk.LabelFrame(left, text="Algorytm", padding=6)
        algo_frame.pack(fill=tk.X, pady=(0, 8))
        self.algo_var = tk.StringVar(value="sa")
        ttk.Radiobutton(
            algo_frame,
            text="Hill Climbing (lokalnie)",
            variable=self.algo_var,
            value="hc",
            command=self._on_algo_change,
        ).pack(anchor=tk.W)
        ttk.Radiobutton(
            algo_frame,
            text="Symulowane wyżarzanie (globalnie)",
            variable=self.algo_var,
            value="sa",
            command=self._on_algo_change,
        ).pack(anchor=tk.W)

        # Strategia ochładzania (dla SA)
        self.cool_frame = ttk.LabelFrame(left, text="Strategia ochładzania (SA)", padding=6)
        self.cool_frame.pack(fill=tk.X, pady=(0, 8))
        self.cooling_var = tk.StringVar(value="geometric")
        self.rb_geo = ttk.Radiobutton(
            self.cool_frame, text="Geometryczna (T *= α)", variable=self.cooling_var, value="geometric"
        )
        self.rb_geo.pack(anchor=tk.W)
        self.rb_lin = ttk.Radiobutton(
            self.cool_frame, text="Liniowa (T -= ΔT)", variable=self.cooling_var, value="linear"
        )
        self.rb_lin.pack(anchor=tk.W)

        # Parametry
        param_frame = ttk.LabelFrame(left, text="Parametry", padding=6)
        param_frame.pack(fill=tk.X, pady=(0, 8))

        self.random_start_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            param_frame,
            text="Losowy punkt startowy x0",
            variable=self.random_start_var,
            command=self._on_start_mode_change,
        ).grid(row=0, column=0, columnspan=2, sticky=tk.W, pady=(0, 4))

        ttk.Label(param_frame, text="x0 (ręczne):").grid(row=1, column=0, sticky=tk.W)
        self.x0_var = tk.StringVar(value="2.5")
        self.x0_entry = ttk.Entry(param_frame, textvariable=self.x0_var, width=12, state=tk.DISABLED)
        self.x0_entry.grid(row=1, column=1, sticky=tk.E, pady=2)

        ttk.Label(param_frame, text="Krok HC (Δx):").grid(row=2, column=0, sticky=tk.W)
        self.hc_step_var = tk.StringVar(value="0.05")
        self.hc_step_entry = ttk.Entry(param_frame, textvariable=self.hc_step_var, width=12)
        self.hc_step_entry.grid(row=2, column=1, sticky=tk.E, pady=2)

        ttk.Label(param_frame, text="Temp. początkowa T0:").grid(row=3, column=0, sticky=tk.W)
        self.t0_var = tk.StringVar(value="25.0")
        self.t0_entry = ttk.Entry(param_frame, textvariable=self.t0_var, width=12)
        self.t0_entry.grid(row=3, column=1, sticky=tk.E, pady=2)

        ttk.Label(param_frame, text="Współczynnik α (geom.):").grid(row=4, column=0, sticky=tk.W)
        self.alpha_var = tk.StringVar(value="0.97")
        self.alpha_entry = ttk.Entry(param_frame, textvariable=self.alpha_var, width=12)
        self.alpha_entry.grid(row=4, column=1, sticky=tk.E, pady=2)

        ttk.Label(param_frame, text="Max liczba kroków:").grid(row=5, column=0, sticky=tk.W)
        self.max_steps_var = tk.StringVar(value="220")
        ttk.Entry(param_frame, textvariable=self.max_steps_var, width=12).grid(row=5, column=1, sticky=tk.E, pady=2)

        ttk.Label(param_frame, text="Opóźnienie animacji (ms):").grid(row=6, column=0, sticky=tk.W)
        self.delay_var = tk.StringVar(value="60")
        ttk.Entry(param_frame, textvariable=self.delay_var, width=12).grid(row=6, column=1, sticky=tk.E, pady=2)

        # Przyciski sterujące
        btn_frame = ttk.Frame(left)
        btn_frame.pack(fill=tk.X, pady=(2, 8))
        ttk.Button(btn_frame, text="Rysuj funkcję", command=self.plot_function_only).pack(fill=tk.X, pady=2)
        ttk.Button(btn_frame, text="Start", command=self.start).pack(fill=tk.X, pady=2)

        row_btns = ttk.Frame(btn_frame)
        row_btns.pack(fill=tk.X, pady=2)
        self.pause_btn = ttk.Button(row_btns, text="Pauza", command=self.toggle_pause)
        self.pause_btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 3))
        ttk.Button(row_btns, text="Krok", command=self.single_step).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=(3, 0)
        )
        ttk.Button(btn_frame, text="Reset", command=self.reset).pack(fill=tk.X, pady=2)

        # Wyniki
        res_frame = ttk.LabelFrame(left, text="Wynik", padding=8)
        res_frame.pack(fill=tk.X, pady=(4, 0))
        self.status_var = tk.StringVar(value="Gotowy.")
        self.best_var = tk.StringVar(value="Ekstremum: x = -, y = -")
        self.curr_var = tk.StringVar(value="Bieżący: x = -, y = -")
        ttk.Label(res_frame, textvariable=self.status_var, wraplength=260).pack(anchor=tk.W, pady=(0, 4))
        ttk.Label(res_frame, textvariable=self.curr_var, wraplength=260).pack(anchor=tk.W, pady=(0, 2))
        ttk.Label(res_frame, textvariable=self.best_var, font=("TkDefaultFont", 9, "bold"), wraplength=260).pack(
            anchor=tk.W
        )

        # Wykresy (prawa strona)
        right = ttk.Frame(self.master, padding=(0, 10, 10, 10))
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.fig = Figure(figsize=(8.2, 6.4), dpi=100)
        gs = self.fig.add_gridspec(2, 1, height_ratios=[2.3, 1.0], hspace=0.32)
        self.ax_func = self.fig.add_subplot(gs[0])
        self.ax_prog = self.fig.add_subplot(gs[1])
        self.ax_temp = self.ax_prog.twinx()

        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _apply_preset(self, _event=None) -> None:
        key = self.preset_var.get()
        if key in PRESETS:
            formula, xmin, xmax = PRESETS[key]
            self.formula_var.set(formula)
            self.xmin_var.set(xmin)
            self.xmax_var.set(xmax)
            self.plot_function_only()

    def _on_start_mode_change(self) -> None:
        state = tk.DISABLED if self.random_start_var.get() else tk.NORMAL
        self.x0_entry.configure(state=state)

    def _on_algo_change(self) -> None:
        is_sa = self.algo_var.get() == "sa"
        sa_state = tk.NORMAL if is_sa else tk.DISABLED
        hc_state = tk.DISABLED if is_sa else tk.NORMAL
        self.rb_geo.configure(state=sa_state)
        self.rb_lin.configure(state=sa_state)
        self.t0_entry.configure(state=sa_state)
        self.alpha_entry.configure(state=sa_state)
        self.hc_step_entry.configure(state=hc_state)

    def _cancel_timer(self) -> None:
        if self.after_id is not None:
            self.master.after_cancel(self.after_id)
            self.after_id = None

    def _parse_inputs(self) -> bool:
        try:
            self.func, self.expr_str = parse_function(self.formula_var.get())
            self.x_min = float(self.xmin_var.get())
            self.x_max = float(self.xmax_var.get())
            if self.x_min >= self.x_max:
                raise ValueError("x_min musi być mniejsze niż x_max.")
            return True
        except Exception as exc:
            messagebox.showerror("Błąd danych wejściowych", str(exc))
            return False

    def _clear_history(self) -> None:
        self.steps_hist.clear()
        self.x_hist.clear()
        self.y_curr_hist.clear()
        self.y_best_hist.clear()
        self.temp_hist.clear()

    def plot_function_only(self) -> None:
        self._cancel_timer()
        self.running = False
        self.paused = False
        self.generator = None
        self._clear_history()
        if not self._parse_inputs():
            return
        self._draw_frame(state=None)
        self.status_var.set("Narysowano funkcję. Kliknij Start.")
        self.curr_var.set("Bieżący: x = -, y = -")
        self.best_var.set("Ekstremum: x = -, y = -")

    def _init_generator(self) -> bool:
        if not self._parse_inputs():
            return False
        try:
            x_start = None if self.random_start_var.get() else float(self.x0_var.get())
            max_steps = int(self.max_steps_var.get())
            if max_steps < 1:
                raise ValueError("Max liczba kroków musi być >= 1.")

            if self.algo_var.get() == "hc":
                step_size = float(self.hc_step_var.get())
                self.generator = hill_climbing(
                    self.func,
                    self.x_min,
                    self.x_max,
                    extremum=self.extremum_var.get(),  # type: ignore[arg-type]
                    x_start=x_start,
                    step_size=step_size,
                    max_steps=max_steps,
                )
            else:
                t0 = float(self.t0_var.get())
                alpha = float(self.alpha_var.get())
                self.generator = simulated_annealing(
                    self.func,
                    self.x_min,
                    self.x_max,
                    extremum=self.extremum_var.get(),  # type: ignore[arg-type]
                    cooling=self.cooling_var.get(),  # type: ignore[arg-type]
                    x_start=x_start,
                    t_start=t0,
                    alpha=alpha,
                    max_steps=max_steps,
                )
            self._clear_history()
            return True
        except Exception as exc:
            messagebox.showerror("Błąd parametrów", str(exc))
            return False

    def start(self) -> None:
        self._cancel_timer()
        if not self._init_generator():
            return
        self.running = True
        self.paused = False
        self.pause_btn.configure(text="Pauza")
        self._step_loop()

    def toggle_pause(self) -> None:
        if not self.running:
            return
        self.paused = not self.paused
        if self.paused:
            self._cancel_timer()
            self.pause_btn.configure(text="Wznów")
            self.status_var.set("Wstrzymano.")
        else:
            self.pause_btn.configure(text="Pauza")
            self._step_loop()

    def single_step(self) -> None:
        self._cancel_timer()
        if self.generator is None:
            if not self._init_generator():
                return
            self.running = True
            self.paused = True
            self.pause_btn.configure(text="Wznów")
        else:
            self.paused = True
            self.pause_btn.configure(text="Wznów")
        self._advance_one()

    def reset(self) -> None:
        self.plot_function_only()

    def _step_loop(self) -> None:
        if not self.running or self.paused:
            return
        if not self._advance_one():
            return
        try:
            delay = max(10, int(self.delay_var.get()))
        except ValueError:
            delay = 60
        self.after_id = self.master.after(delay, self._step_loop)

    def _advance_one(self) -> bool:
        if self.generator is None:
            return False
        try:
            state = next(self.generator)
        except StopIteration:
            self.running = False
            return False

        self.steps_hist.append(state.step)
        self.x_hist.append(state.x_curr)
        self.y_curr_hist.append(state.y_curr)
        self.y_best_hist.append(state.y_best)
        if state.temperature is not None:
            self.temp_hist.append(state.temperature)

        self._draw_frame(state)

        temp_info = f" | T = {state.temperature:.4f}" if state.temperature is not None else ""
        self.status_var.set(f"{state.message}")
        self.curr_var.set(f"Bieżący: x = {state.x_curr:.5f}, y = {state.y_curr:.5f}{temp_info}")
        self.best_var.set(f"Ekstremum: x = {state.x_best:.5f}, y = {state.y_best:.5f}")

        if state.finished:
            self.running = False
            self.paused = False
            self.pause_btn.configure(text="Pauza")
            return False
        return True

    def _draw_frame(self, state: Optional[StepState]) -> None:
        self.ax_func.clear()
        self.ax_prog.clear()
        self.ax_temp.clear()

        xs = np.linspace(self.x_min, self.x_max, 1200)
        ys = self.func(xs)
        valid = np.isfinite(ys)

        self.ax_func.plot(xs[valid], ys[valid], color="#1d4ed8", linewidth=1.8, label=f"f(x) = {self.expr_str}")
        self.ax_func.set_xlim(self.x_min, self.x_max)
        self.ax_func.grid(True, linestyle=":", alpha=0.55)
        self.ax_func.set_xlabel("x")
        self.ax_func.set_ylabel("y = f(x)")

        algo_name = "Hill Climbing" if self.algo_var.get() == "hc" else "Symulowane wyżarzanie"
        ext_name = "Minimum" if self.extremum_var.get() == "min" else "Maksimum"
        self.ax_func.set_title(f"{algo_name} – szukanie: {ext_name}")

        if state is not None:
            if len(self.x_hist) > 1:
                self.ax_func.plot(
                    self.x_hist,
                    self.y_curr_hist,
                    color="#94a3b8",
                    linestyle="-",
                    linewidth=0.9,
                    alpha=0.7,
                    label="Ślad",
                )

            if state.x_cand is not None and state.y_cand is not None:
                cand_color = "#f59e0b" if not state.accepted else "#fb923c"
                self.ax_func.scatter(
                    [state.x_cand],
                    [state.y_cand],
                    s=55,
                    facecolors="none",
                    edgecolors=cand_color,
                    linewidths=1.8,
                    zorder=4,
                    label="Kandydat",
                )

            self.ax_func.axvline(state.x_curr, color="#dc2626", linestyle="--", linewidth=1.0, alpha=0.6)
            self.ax_func.scatter(
                [state.x_curr],
                [state.y_curr],
                color="#dc2626",
                s=65,
                zorder=5,
                label="Stan bieżący",
            )
            self.ax_func.scatter(
                [state.x_best],
                [state.y_best],
                color="#16a34a",
                marker="*",
                s=180,
                zorder=6,
                label=f"Najlepsze ({state.x_best:.3f}, {state.y_best:.3f})",
            )

        self.ax_func.legend(loc="upper right", fontsize=8, framealpha=0.9)

        # Dolny wykres: przebieg wartości funkcji i temperatury
        if self.steps_hist:
            self.ax_prog.plot(self.steps_hist, self.y_curr_hist, color="#dc2626", linewidth=1.1, alpha=0.7, label="y bieżące")
            self.ax_prog.plot(self.steps_hist, self.y_best_hist, color="#16a34a", linewidth=1.8, label="y najlepsze")
            self.ax_prog.set_xlabel("Krok")
            self.ax_prog.set_ylabel("f(x)")
            self.ax_prog.grid(True, linestyle=":", alpha=0.55)
            self.ax_prog.legend(loc="upper left", fontsize=8)

            if self.temp_hist and len(self.temp_hist) == len(self.steps_hist):
                self.ax_temp.plot(
                    self.steps_hist,
                    self.temp_hist,
                    color="#f59e0b",
                    linestyle="--",
                    linewidth=1.3,
                    label="Temperatura T",
                )
                self.ax_temp.set_ylabel("Temperatura T", color="#b45309")
                self.ax_temp.tick_params(axis="y", labelcolor="#b45309")
                self.ax_temp.legend(loc="upper right", fontsize=8)
            else:
                self.ax_temp.set_yticks([])
        else:
            self.ax_prog.set_xlabel("Krok")
            self.ax_prog.set_ylabel("f(x)")
            self.ax_prog.grid(True, linestyle=":", alpha=0.55)
            self.ax_temp.set_yticks([])

        self.canvas.draw_idle()


def main() -> None:
    root = tk.Tk()
    ExtremumApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
