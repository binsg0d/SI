"""
LAB 9 - Silnik symulacji Boidów (inteligencja roju).

Implementuje trzy klasyczne reguły Reynoldsa:
1. Cohesion (spójność) - dążenie do środka masy sąsiadów.
2. Separation (separacja) - unikanie kolizji z sąsiadami i przeszkodami.
3. Alignment (wyrównanie) - dopasowanie kierunku i prędkości do sąsiadów.

Obsługuje trzy metryki sąsiedztwa:
- "radius": sąsiedzi w zadanym promieniu R,
- "knn": k najbliższych sąsiadów,
- "mixed": do k najbliższych sąsiadów w promieniu R.

Uwzględnia ograniczenia zwiększające realizm:
- kąt widzenia (FOV, domyślnie 120°),
- maksymalną prędkość i przyspieszenie,
- maksymalną zmianę kierunku na krok (brak migotania / flicker-free).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Literal
import numpy as np

NeighborMetric = Literal["radius", "knn", "mixed"]


@dataclass
class Obstacle:
    x: float
    y: float
    radius: float = 24.0


@dataclass
class SimConfig:
    width: float = 900.0
    height: float = 650.0
    num_boids: int = 60
    metric: NeighborMetric = "mixed"
    radius: float = 90.0
    knn_k: int = 7
    separation_radius: float = 34.0
    fov_deg: float = 120.0
    min_speed: float = 80.0
    max_speed: float = 190.0
    max_accel: float = 260.0
    max_turn_deg: float = 8.0
    cohesion_weight: float = 1.0
    separation_weight: float = 1.6
    alignment_weight: float = 1.1
    obstacle_weight: float = 2.8


@dataclass
class Boid:
    x: float
    y: float
    vx: float
    vy: float
    trail: list[tuple[float, float]] = field(default_factory=list)

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)

    @property
    def heading(self) -> float:
        return math.atan2(self.vy, self.vx)


def _limit_vector(vx: float, vy: float, max_mag: float) -> tuple[float, float]:
    mag = math.hypot(vx, vy)
    if mag > max_mag and mag > 1e-9:
        scale = max_mag / mag
        return vx * scale, vy * scale
    return vx, vy


def _toroidal_diff(x1: float, y1: float, x2: float, y2: float, width: float, height: float) -> tuple[float, float]:
    """Najkrótszy wektor (x2 - x1, y2 - y1) na torusie [0, width) x [0, height)."""
    dx = x2 - x1
    dy = y2 - y1
    if dx > 0.5 * width:
        dx -= width
    elif dx < -0.5 * width:
        dx += width
    if dy > 0.5 * height:
        dy -= height
    elif dy < -0.5 * height:
        dy += height
    return dx, dy


class FlockSimulation:
    """Symulacja stada boidów w przestrzeni 2D z zawijaniem krawędzi (torus)."""

    def __init__(self, config: SimConfig | None = None, seed: int | None = None) -> None:
        self.config = config or SimConfig()
        self.rng = np.random.default_rng(seed)
        self.boids: list[Boid] = []
        self.obstacles: list[Obstacle] = []
        self.last_neighbors_for_first: list[int] = []
        self.reset_flock()

    def reset_flock(self, num_boids: int | None = None) -> None:
        if num_boids is not None:
            self.config.num_boids = num_boids
        self.boids.clear()
        for _ in range(self.config.num_boids):
            x = float(self.rng.uniform(0.0, self.config.width))
            y = float(self.rng.uniform(0.0, self.config.height))
            angle = float(self.rng.uniform(0.0, 2.0 * math.pi))
            speed = float(self.rng.uniform(self.config.min_speed, self.config.max_speed))
            self.boids.append(Boid(x=x, y=y, vx=speed * math.cos(angle), vy=speed * math.sin(angle)))
        self.last_neighbors_for_first = []

    def add_obstacle(self, x: float, y: float, radius: float = 24.0) -> None:
        self.obstacles.append(Obstacle(x=x, y=y, radius=radius))

    def remove_obstacle_near(self, x: float, y: float, tolerance: float = 12.0) -> bool:
        for i, obs in enumerate(self.obstacles):
            if math.hypot(obs.x - x, obs.y - y) <= obs.radius + tolerance:
                self.obstacles.pop(i)
                return True
        return False

    def clear_obstacles(self) -> None:
        self.obstacles.clear()

    def _find_neighbors(self, idx: int) -> list[tuple[int, float, float, float]]:
        """Zwraca listę (neighbor_idx, dist, dx, dy) zgodnie z FOV i wybraną metryką."""
        cfg = self.config
        me = self.boids[idx]
        me_speed = me.speed
        if me_speed > 1e-9:
            hx, hy = me.vx / me_speed, me.vy / me_speed
        else:
            hx, hy = 1.0, 0.0

        cos_half_fov = math.cos(math.radians(cfg.fov_deg) * 0.5)
        candidates: list[tuple[int, float, float, float]] = []

        for j, other in enumerate(self.boids):
            if j == idx:
                continue
            dx, dy = _toroidal_diff(me.x, me.y, other.x, other.y, cfg.width, cfg.height)
            dist = math.hypot(dx, dy)
            if dist < 1e-9:
                continue

            # Sprawdzenie kąta widzenia (FOV)
            if cfg.fov_deg < 359.9:
                cos_angle = (hx * dx + hy * dy) / dist
                if cos_angle < cos_half_fov:
                    continue

            if cfg.metric == "radius":
                if dist <= cfg.radius:
                    candidates.append((j, dist, dx, dy))
            elif cfg.metric == "knn":
                candidates.append((j, dist, dx, dy))
            else:  # "mixed": odległość + kNN
                if dist <= cfg.radius:
                    candidates.append((j, dist, dx, dy))

        if cfg.metric in ("knn", "mixed") and len(candidates) > cfg.knn_k:
            candidates.sort(key=lambda item: item[1])
            candidates = candidates[: max(1, cfg.knn_k)]

        return candidates

    def _steer_toward(self, boid: Boid, target_dx: float, target_dy: float) -> tuple[float, float]:
        mag = math.hypot(target_dx, target_dy)
        if mag < 1e-9:
            return 0.0, 0.0
        desired_vx = (target_dx / mag) * self.config.max_speed
        desired_vy = (target_dy / mag) * self.config.max_speed
        return _limit_vector(desired_vx - boid.vx, desired_vy - boid.vy, self.config.max_accel)

    def step(self, dt: float = 0.016, keep_trails: bool = False, trail_len: int = 14) -> None:
        """Wykonuje jeden krok symulacji dla wszystkich boidów."""
        cfg = self.config
        n = len(self.boids)
        if n == 0:
            return

        new_states: list[tuple[float, float, float, float]] = []
        max_turn_rad = math.radians(cfg.max_turn_deg)

        for i, boid in enumerate(self.boids):
            neighbors = self._find_neighbors(i)
            if i == 0:
                self.last_neighbors_for_first = [nb[0] for nb in neighbors]

            coh_fx = coh_fy = 0.0
            sep_fx = sep_fy = 0.0
            ali_fx = ali_fy = 0.0
            obs_fx = obs_fy = 0.0

            if neighbors:
                # 1. Cohesion: środek masy sąsiadów (względem bieżącego boida)
                avg_dx = sum(dx for _, _, dx, _ in neighbors) / len(neighbors)
                avg_dy = sum(dy for _, _, _, dy in neighbors) / len(neighbors)
                coh_fx, coh_fy = self._steer_toward(boid, avg_dx, avg_dy)

                # 2. Alignment: średni kierunek (prędkość) sąsiadów
                avg_vx = sum(self.boids[j].vx for j, _, _, _ in neighbors) / len(neighbors)
                avg_vy = sum(self.boids[j].vy for j, _, _, _ in neighbors) / len(neighbors)
                ali_fx, ali_fy = self._steer_toward(boid, avg_vx, avg_vy)

                # 3. Separation: odpychanie od zbyt bliskich sąsiadów
                rep_x = rep_y = 0.0
                sep_count = 0
                for _, dist, dx, dy in neighbors:
                    if dist < cfg.separation_radius:
                        weight = 1.0 / max(dist, 1.0)
                        rep_x -= (dx / dist) * weight
                        rep_y -= (dy / dist) * weight
                        sep_count += 1
                if sep_count > 0:
                    sep_fx, sep_fy = self._steer_toward(boid, rep_x, rep_y)

            # Separacja od przeszkód (obiektów na planszy)
            if self.obstacles:
                orep_x = orep_y = 0.0
                for obs in self.obstacles:
                    dx, dy = _toroidal_diff(boid.x, boid.y, obs.x, obs.y, cfg.width, cfg.height)
                    dist = math.hypot(dx, dy)
                    safe_dist = obs.radius + cfg.separation_radius + 18.0
                    if dist < safe_dist and dist > 1e-9:
                        strength = ((safe_dist - dist) / safe_dist) ** 2 + 0.2
                        orep_x -= (dx / dist) * strength
                        orep_y -= (dy / dist) * strength
                if abs(orep_x) > 1e-9 or abs(orep_y) > 1e-9:
                    obs_fx, obs_fy = self._steer_toward(boid, orep_x, orep_y)

            # Łączne przyspieszenie i ograniczenie max_accel
            ax = (
                cfg.cohesion_weight * coh_fx
                + cfg.separation_weight * sep_fx
                + cfg.alignment_weight * ali_fx
                + cfg.obstacle_weight * obs_fx
            )
            ay = (
                cfg.cohesion_weight * coh_fy
                + cfg.separation_weight * sep_fy
                + cfg.alignment_weight * ali_fy
                + cfg.obstacle_weight * obs_fy
            )
            ax, ay = _limit_vector(ax, ay, cfg.max_accel)

            # Nowa prędkość przed ograniczeniem kąta
            old_heading = boid.heading
            nvx = boid.vx + ax * dt
            nvy = boid.vy + ay * dt

            speed = math.hypot(nvx, nvy)
            if speed < 1e-9:
                nvx = cfg.min_speed * math.cos(old_heading)
                nvy = cfg.min_speed * math.sin(old_heading)
                speed = cfg.min_speed
            elif speed > cfg.max_speed:
                scale = cfg.max_speed / speed
                nvx *= scale
                nvy *= scale
                speed = cfg.max_speed
            elif speed < cfg.min_speed:
                scale = cfg.min_speed / speed
                nvx *= scale
                nvy *= scale
                speed = cfg.min_speed

            # Ograniczenie maksymalnej zmiany kierunku (flicker-free)
            new_heading = math.atan2(nvy, nvx)
            d_theta = (new_heading - old_heading + math.pi) % (2.0 * math.pi) - math.pi
            if abs(d_theta) > max_turn_rad:
                clamped_heading = old_heading + math.copysign(max_turn_rad, d_theta)
                nvx = speed * math.cos(clamped_heading)
                nvy = speed * math.sin(clamped_heading)

            nx = (boid.x + nvx * dt) % cfg.width
            ny = (boid.y + nvy * dt) % cfg.height
            new_states.append((nx, ny, nvx, nvy))

        for boid, (nx, ny, nvx, nvy) in zip(self.boids, new_states):
            if keep_trails:
                # Jeśli nastąpiło zawinięcie krawędzi, wyczyść ślad
                if abs(nx - boid.x) > cfg.width * 0.5 or abs(ny - boid.y) > cfg.height * 0.5:
                    boid.trail.clear()
                else:
                    boid.trail.append((boid.x, boid.y))
                    if len(boid.trail) > trail_len:
                        boid.trail.pop(0)
            else:
                boid.trail.clear()

            boid.x = nx
            boid.y = ny
            boid.vx = nvx
            boid.vy = nvy
