#!/usr/bin/env python3
"""
LAB 9 - Graficzna symulacja Boidów w czasie rzeczywistym (Tkinter Canvas).

Sterowanie myszą na planszy:
- Lewy przycisk myszy: dodaj przeszkodę
- Prawy przycisk myszy: usuń przeszkodę
"""

from __future__ import annotations

import math
import time
import tkinter as tk
from tkinter import ttk

from boids import FlockSimulation, SimConfig


class BoidsApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("LAB 9 – Symulacja Boidów (Swarm Intelligence)")
        self.root.configure(bg="#111827")

        self.config = SimConfig(width=880.0, height=640.0, num_boids=65)
        self.sim = FlockSimulation(self.config, seed=42)
        # Dwie początkowe przeszkody na planszy
        self.sim.add_obstacle(300.0, 320.0, radius=26.0)
        self.sim.add_obstacle(580.0, 320.0, radius=26.0)

        self.paused = False
        self.show_fov = tk.BooleanVar(value=True)
        self.show_trails = tk.BooleanVar(value=False)
        self.metric_var = tk.StringVar(value=self.config.metric)

        self._last_time = time.perf_counter()
        self._fps = 0.0

        self._build_ui()
        self._schedule_tick()

    def _build_ui(self) -> None:
        main_frame = tk.Frame(self.root, bg="#111827")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        # Lewa strona: Canvas symulacji
        canvas_frame = tk.Frame(main_frame, bg="#1f2937", bd=1, relief=tk.SOLID)
        canvas_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(
            canvas_frame,
            width=int(self.config.width),
            height=int(self.config.height),
            bg="#0f172a",
            highlightthickness=0,
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Button-1>", self._on_left_click)
        self.canvas.bind("<Button-3>", self._on_right_click)

        # Prawa strona: Panel sterowania
        panel = tk.Frame(main_frame, width=300, bg="#1e293b", padx=12, pady=10)
        panel.pack(side=tk.RIGHT, fill=tk.Y, padx=(8, 0))
        panel.pack_propagate(False)

        tk.Label(
            panel,
            text="Parametry symulacji",
            font=("TkDefaultFont", 12, "bold"),
            fg="#f8fafc",
            bg="#1e293b",
        ).pack(anchor="w", pady=(0, 8))

        self.status_label = tk.Label(
            panel,
            text="FPS: -- | Boidy: 65",
            font=("TkDefaultFont", 9),
            fg="#94a3b8",
            bg="#1e293b",
        )
        self.status_label.pack(anchor="w", pady=(0, 8))

        # Metryka sąsiedztwa
        metric_box = tk.LabelFrame(
            panel,
            text="Metryka sąsiedztwa",
            fg="#e2e8f0",
            bg="#1e293b",
            padx=8,
            pady=4,
        )
        metric_box.pack(fill=tk.X, pady=(0, 8))

        for label, val in [
            ("Odległość (promień)", "radius"),
            ("kNN (k najbliższych)", "knn"),
            ("Mieszana (promień + kNN)", "mixed"),
        ]:
            tk.Radiobutton(
                metric_box,
                text=label,
                variable=self.metric_var,
                value=val,
                command=self._on_metric_change,
                fg="#e2e8f0",
                bg="#1e293b",
                selectcolor="#0f172a",
                activebackground="#1e293b",
                activeforeground="#38bdf8",
            ).pack(anchor="w")

        # Suwaki parametrów
        self._add_slider(panel, "Promień sąsiedztwa (R)", 25, 220, self.config.radius, self._set_radius)
        self._add_slider(panel, "Liczba sąsiadów (kNN)", 1, 25, self.config.knn_k, self._set_knn, is_int=True)
        self._add_slider(panel, "Kąt widzenia FOV (°)", 30, 360, self.config.fov_deg, self._set_fov)
        self._add_slider(panel, "Max prędkość", 60, 360, self.config.max_speed, self._set_max_speed)
        self._add_slider(panel, "Max przyspieszenie", 50, 500, self.config.max_accel, self._set_max_accel)
        self._add_slider(panel, "Max skręt (°/krok)", 1, 30, self.config.max_turn_deg, self._set_max_turn)
        self._add_slider(panel, "Waga: Cohesion", 0.0, 3.0, self.config.cohesion_weight, self._set_cohesion, res=0.1)
        self._add_slider(panel, "Waga: Separation", 0.0, 4.0, self.config.separation_weight, self._set_separation, res=0.1)
        self._add_slider(panel, "Waga: Alignment", 0.0, 3.0, self.config.alignment_weight, self._set_alignment, res=0.1)
        self.num_boids_var = tk.IntVar(value=self.config.num_boids)
        self._add_slider(
            panel,
            "Liczba boidów",
            10,
            150,
            self.config.num_boids,
            lambda v: self.num_boids_var.set(int(float(v))),
            is_int=True,
        )

        # Opcje wizualizacji
        tk.Checkbutton(
            panel,
            text="Pokaż FOV i sąsiadów (Boid #0)",
            variable=self.show_fov,
            fg="#e2e8f0",
            bg="#1e293b",
            selectcolor="#0f172a",
            activebackground="#1e293b",
        ).pack(anchor="w", pady=(4, 0))

        tk.Checkbutton(
            panel,
            text="Ślady ruchu (trails)",
            variable=self.show_trails,
            fg="#e2e8f0",
            bg="#1e293b",
            selectcolor="#0f172a",
            activebackground="#1e293b",
        ).pack(anchor="w", pady=(0, 6))

        # Przyciski akcji
        btn_frame = tk.Frame(panel, bg="#1e293b")
        btn_frame.pack(fill=tk.X, pady=(4, 0))

        self.pause_btn = ttk.Button(btn_frame, text="Pauza", command=self._toggle_pause)
        self.pause_btn.pack(fill=tk.X, pady=2)

        ttk.Button(btn_frame, text="Resetuj stado", command=self._reset_flock).pack(fill=tk.X, pady=2)
        ttk.Button(btn_frame, text="Wyczyść przeszkody", command=self.sim.clear_obstacles).pack(fill=tk.X, pady=2)

        tk.Label(
            panel,
            text="LPM: dodaj przeszkodę | PPM: usuń",
            font=("TkDefaultFont", 8),
            fg="#94a3b8",
            bg="#1e293b",
        ).pack(anchor="w", pady=(6, 0))

    def _add_slider(
        self,
        parent: tk.Widget,
        label: str,
        from_: float,
        to: float,
        initial: float,
        command,
        res: float = 1.0,
        is_int: bool = False,
    ) -> None:
        frame = tk.Frame(parent, bg="#1e293b")
        frame.pack(fill=tk.X, pady=1)
        scale = tk.Scale(
            frame,
            label=label,
            from_=from_,
            to=to,
            resolution=1 if is_int else res,
            orient=tk.HORIZONTAL,
            command=command,
            bg="#1e293b",
            fg="#cbd5e1",
            troughcolor="#0f172a",
            highlightthickness=0,
            bd=0,
            font=("TkDefaultFont", 8),
            length=260,
        )
        scale.set(initial)
        scale.pack(fill=tk.X)

    def _on_metric_change(self) -> None:
        self.config.metric = self.metric_var.get()  # type: ignore[assignment]

    def _set_radius(self, val: str) -> None:
        self.config.radius = float(val)

    def _set_knn(self, val: str) -> None:
        self.config.knn_k = int(float(val))

    def _set_fov(self, val: str) -> None:
        self.config.fov_deg = float(val)

    def _set_max_speed(self, val: str) -> None:
        self.config.max_speed = float(val)
        self.config.min_speed = min(self.config.min_speed, self.config.max_speed * 0.6)

    def _set_max_accel(self, val: str) -> None:
        self.config.max_accel = float(val)

    def _set_max_turn(self, val: str) -> None:
        self.config.max_turn_deg = float(val)

    def _set_cohesion(self, val: str) -> None:
        self.config.cohesion_weight = float(val)

    def _set_separation(self, val: str) -> None:
        self.config.separation_weight = float(val)

    def _set_alignment(self, val: str) -> None:
        self.config.alignment_weight = float(val)

    def _toggle_pause(self) -> None:
        self.paused = not self.paused
        self.pause_btn.config(text="Wznów" if self.paused else "Pauza")

    def _reset_flock(self) -> None:
        self.sim.reset_flock(self.num_boids_var.get())

    def _on_left_click(self, event: tk.Event) -> None:
        self.sim.add_obstacle(float(event.x), float(event.y), radius=24.0)

    def _on_right_click(self, event: tk.Event) -> None:
        self.sim.remove_obstacle_near(float(event.x), float(event.y))

    def _draw_scene(self) -> None:
        self.canvas.delete("all")

        # Przeszkody
        for obs in self.sim.obstacles:
            self.canvas.create_oval(
                obs.x - obs.radius,
                obs.y - obs.radius,
                obs.x + obs.radius,
                obs.y + obs.radius,
                fill="#475569",
                outline="#ef4444",
                width=2,
            )

        # Wizualizacja FOV i sąsiadów dla Boida #0
        if self.show_fov.get() and self.sim.boids:
            b0 = self.sim.boids[0]
            r = self.config.radius if self.config.metric != "knn" else 130.0
            heading_deg = math.degrees(-b0.heading)
            fov = self.config.fov_deg
            if fov < 359.9:
                self.canvas.create_arc(
                    b0.x - r,
                    b0.y - r,
                    b0.x + r,
                    b0.y + r,
                    start=heading_deg - fov * 0.5,
                    extent=fov,
                    fill="#1e3a5f",
                    outline="#38bdf8",
                    dash=(3, 3),
                    stipple="gray25",
                )
            else:
                self.canvas.create_oval(
                    b0.x - r,
                    b0.y - r,
                    b0.x + r,
                    b0.y + r,
                    outline="#38bdf8",
                    dash=(3, 3),
                )

            for nb_idx in self.sim.last_neighbors_for_first:
                nb = self.sim.boids[nb_idx]
                if math.hypot(nb.x - b0.x, nb.y - b0.y) < self.config.width * 0.45:
                    self.canvas.create_line(b0.x, b0.y, nb.x, nb.y, fill="#38bdf8", width=1, dash=(2, 2))

        # Ślady i trójkąty boidów
        for i, boid in enumerate(self.sim.boids):
            if self.show_trails.get() and len(boid.trail) >= 2:
                pts = [coord for pt in boid.trail for coord in pt] + [boid.x, boid.y]
                self.canvas.create_line(*pts, fill="#334155", width=1.5)

            angle = boid.heading
            size = 10.5 if i == 0 and self.show_fov.get() else 8.5
            tip_x = boid.x + math.cos(angle) * size * 1.35
            tip_y = boid.y + math.sin(angle) * size * 1.35
            left_x = boid.x + math.cos(angle + 2.45) * size * 0.85
            left_y = boid.y + math.sin(angle + 2.45) * size * 0.85
            right_x = boid.x + math.cos(angle - 2.45) * size * 0.85
            right_y = boid.y + math.sin(angle - 2.45) * size * 0.85

            fill_color = "#f59e0b" if (i == 0 and self.show_fov.get()) else "#38bdf8"
            outline_color = "#fef3c7" if (i == 0 and self.show_fov.get()) else "#e0f2fe"

            self.canvas.create_polygon(
                tip_x,
                tip_y,
                left_x,
                left_y,
                right_x,
                right_y,
                fill=fill_color,
                outline=outline_color,
                width=1,
            )

    def _schedule_tick(self) -> None:
        now = time.perf_counter()
        dt = min(0.05, max(0.001, now - self._last_time))
        self._last_time = now
        self._fps = 0.9 * self._fps + 0.1 * (1.0 / dt)

        # Aktualizuj rozmiar planszy przy zmianie rozmiaru okna
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw > 100 and ch > 100:
            self.config.width = float(cw)
            self.config.height = float(ch)

        if not self.paused:
            self.sim.step(dt=dt, keep_trails=self.show_trails.get())

        self._draw_scene()
        self.status_label.config(
            text=f"FPS: {self._fps:4.1f} | Boidy: {len(self.sim.boids)} | Metryka: {self.config.metric}"
        )
        self.root.after(16, self._schedule_tick)


def main() -> None:
    root = tk.Tk()
    BoidsApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
