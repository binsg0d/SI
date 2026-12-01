# LAB7 – Hill Climbing & Symulowane Wyżarzanie (Simulated Annealing)

Program do wyszukiwania ekstremum (minimum lub maksimum) dowolnej funkcji jednej zmiennej `x` na zadanym przedziale z animacją kroków działania algorytmu.

## Funkcjonalności

- **Parser wzorów funkcji (`SymPy`)**: obsługuje zapisy typu `y = x^2 - 10*cos(2*pi*x) + x/5`, `f(x) = ...` oraz same wyrażenia (w tym mnożenie niejawne i potęgowanie `^`).
- **Wybór dziedziny** `[x_min, x_max]` oraz **rodzaju ekstremum** (`Minimum` / `Maksimum`).
- **Dwa algorytmy optymalizacji**:
  - **Hill Climbing** – przeszukiwanie lokalne najbliższych sąsiadów (`x - Δx`, `x + Δx`).
  - **Symulowane wyżarzanie (Simulated Annealing)** – przeszukiwanie globalne z możliwością akceptacji gorszych stanów z prawdopodobieństwem `exp(-Δ / T)` i zakresem skoku malejącym wraz z temperaturą.
- **Wybór strategii ochładzania** dla symulowanego wyżarzania:
  - **Geometryczna**: `T = T * α`
  - **Liniowa**: `T = max(0, T - ΔT)`
- **Animacja GUI (`Tkinter` + `Matplotlib`)**: wykres funkcji z bieżącym punktem, kandydatem, śladem oraz najlepszym znalezionym ekstremum, a także wykres zbieżności i spadku temperatury w czasie.

## Wymagania

- Python 3.10+
- `numpy`
- `sympy`
- `matplotlib`
- `tkinter`

## Uruchomienie

```bash
python3 main.py
```
