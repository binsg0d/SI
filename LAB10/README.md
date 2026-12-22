# LAB10 – Perceptron (reguła perceptronu)

Implementacja pojedynczego neuronu (perceptronu) uczonego regułą perceptronu dla problemu klasyfikacji binarnej dwóch klas (`y ∈ {-1, 1}`).

## Opis implementacji

- **Dane uczące**: 8 wektorów wejściowych `p_i = [1, x1, x2]` (pierwszy element `x0 = 1` reprezentuje bias włączony bezpośrednio do wektora wag `w = [w0, w1, w2]`) oraz odpowiadające im klasy `t_i = [y]`.
- **Funkcja aktywacji**: progowa bipolarna:
  - `f(s) = +1` dla `s >= 0`
  - `f(s) = -1` dla `s < 0`
  gdzie `s = w · p_i` (iloczyn skalarny).
- **Tasowanie danych**: pomiędzy każdą epoką kolejność próbek jest losowo mieszana (`rng.permutation`).
- **Warunek stopu**: poprawna klasyfikacja wszystkich 8 próbek w całej epoce lub osiągnięcie limitu iteracji (`max_iter = 1000`).
- **Wizualizacja**: po każdej modyfikacji wag generowany jest wykres przedstawiający punkty obu klas, wyróżnioną próbkę korygującą oraz aktualną prostą separującą `w0 + w1*x1 + w2*x2 = 0`.

## Uruchomienie

```bash
python3 perceptron.py
```

Opcjonalne parametry:
- `--lr` – współczynnik uczenia (domyślnie `0.5`)
- `--max-iter` – maksymalna liczba epok (domyślnie `1000`)
- `--seed` – ziarno generatora losowego (domyślnie `42`, wartość `-1` oznacza losowe ziarno)

## Generowane pliki

- `plots/step_000.png`, `plots/step_001.png`, ... – wykresy po każdej aktualizacji wag
- `final_decision_boundary.png` – wykres końcowej granicy decyzyjnej
- `perceptron_steps.png` – zbiorcza siatka wybranych kroków uczenia
- `perceptron_learning.gif` – animacja przedstawiająca obrót i przesunięcia prostej podczas uczenia
