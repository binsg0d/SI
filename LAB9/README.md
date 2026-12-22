# LAB9 – Boidy (Swarm Intelligence)

Graficzna symulacja zachowań stadnych (Boids) działająca w czasie rzeczywistym w oparciu o `Tkinter Canvas` i `NumPy`.

## Zaimplementowane zasady i funkcje

1. **Reguły Reynoldsa**:
   - **Cohesion** – lot w kierunku środka masy sąsiednich boidów.
   - **Separation** – zachowanie bezpiecznego odstępu od innych boidów oraz przeszkód na planszy.
   - **Alignment** – dopasowanie kierunku i prędkości ruchu do średniego kierunku sąsiadów.
2. **Metryki sąsiedztwa**:
   - **Odległość (promień `R`)** – wszyscy widoczni sąsiedzi w promieniu `R`.
   - **kNN (`k` najbliższych sąsiadów)** – `k` najbliższych widocznych boidów.
   - **Mieszana (promień + kNN)** – do `k` najbliższych widocznych boidów w promieniu `R`.
3. **Realizm ruchu**:
   - Ograniczenie kąta widzenia (**FOV**, domyślnie `120°`) wraz z podglądem stożka widzenia dla wybranego boida (`Boid #0`).
   - Ograniczenie maksymalnej prędkości (`max_speed`) i przyspieszenia (`max_accel`).
   - Ograniczenie maksymalnej zmiany kierunku na krok (`max_turn_deg`), eliminujące migotanie/drgania (*flicker-free*).
4. **Interakcja**:
   - Lewy przycisk myszy na planszy dodaje przeszkodę, prawy usuwa przeszkodę.
   - Suwaki pozwalają na bieżąco zmieniać wagi reguł, parametry metryk, FOV, limity ruchu oraz liczbę boidów.

## Uruchomienie

```bash
python3 main.py
```
