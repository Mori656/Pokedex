# Pokédex AI – klasyfikacja Pokémonów I generacji

Sieć ResNet-18 **trenowana od podstaw** (bez wag pretrenowanych) rozpoznaje 149 Pokémonów pierwszej generacji na podstawie zdjęcia. Projekt zawiera analizę danych, trening z nadzorem temperatury GPU, ewaluację z analizą błędów oraz dashboard w Streamlit z rozpoznawaniem na żywo.

Projekt z przedmiotu *Sieci neuronowe i uczenie głębokie* – Akademia Tarnowska, 2026.
Autorzy: Marcel Nosek, Konrad Jasiński.

## Wyniki

Zbiór testowy: około 4 000 zdjęć, których model nie widział podczas treningu ani wyboru najlepszej epoki.

| Metryka | Wynik | Losowe zgadywanie |
|---|---|---|
| Top-1 Accuracy | **78,27%** | 0,67% |
| Top-5 Accuracy | **91,12%** | 3,36% |
| Macro F1 | **0,781** | – |

Trening: 25 epok, około 44 minuty na RTX 5070 (przed dodaniem cache obrazów), najlepszy checkpoint z epoki 24.

## Jak to działa

1. **Dane** – [Pokemon Gen 1 Image Dataset](https://www.kaggle.com/datasets/adamstanley537/pokemon-gen-1-image-dataset-27000-images) (około 27 tys. zdjęć). Duplikaty są usuwane po hashu SHA-256, a podział 70/15/15 jest stratyfikowany.
2. **Preprocessing** – przezroczystość zamieniana na białe tło, potem *letterbox* do 224×224: zdjęcie zmniejszone z zachowaniem proporcji, bez rozciągania.
3. **Model** – własna implementacja ResNet-18 (około 11,3 mln parametrów, inicjalizacja Kaiming He) z Dropoutem przed warstwą wyjściową.
4. **Wyjaśnialność** – Grad-CAM na ostatnim bloku rezydualnym (`layer4`) pokazuje, które fragmenty zdjęcia wpływają na wynik; mapa t-SNE wektorów cech pokazuje, jak model grupuje Pokémony.
5. **Trening** – AdamW, CosineAnnealingLR, mieszana precyzja (AMP), early stopping, augmentacja (odbicie, obrót, jasność i kontrast) tylko na zbiorze treningowym.
6. **Bezpieczeństwo GPU** – `gpu_guard.py` ogranicza zużycie VRAM i obciążenie karty, a przy przegrzaniu wstrzymuje albo przerywa trening.

## Struktura

| Plik | Opis |
|---|---|
| `train_pokemon.py` | Trening, ewaluacja (`--eval-only`), sanity check i smoke test |
| `preprocessing.py` | Letterbox 224×224 – wspólny dla treningu, EDA i dashboardu |
| `gpu_guard.py` | Limity VRAM, obciążenia i temperatury karty |
| `eda_pokemon.py` | Analiza danych → `wykresy_eda/` |
| `dashboard.py` | Dashboard Streamlit: wyniki, dane, analiza błędów, rozpoznawanie |
| `kaggle_data_download.py` | Pobieranie zbioru danych z Kaggle |
| `Instrukcja_Testow_i_Treningu.md` | Szczegółowa instrukcja i uzasadnienie decyzji projektowych |

## Instalacja

Wymagany Python 3.10+ i, do treningu, karta NVIDIA ze sterownikiem w wersji 570 lub nowszej.

```bash
git clone <adres-repozytorium>
cd <folder-repozytorium>
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

# 1. PyTorch z obsługą GPU (CUDA 12.8 - działa też na RTX 50xx)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
# 2. Pozostałe biblioteki
pip install -r requirements.txt
```

Kolejność ma znaczenie. Zwykły `pip install torch` na Windowsie instaluje wersję bez obsługi GPU i trening nie wystartuje. Sprawdzenie: `python -c "import torch; print(torch.cuda.is_available())"` powinno wypisać `True`. Dla starszych kart (GTX 10xx) zamiast `cu128` użyj `cu126`. Bez karty NVIDIA pomiń krok 1.

## Pobranie danych

```bash
python kaggle_data_download.py
```

Skrypt wypisze ścieżkę, pod którą pobrał dane. Możesz ją przekazywać jako `--data-dir` albo skopiować folder `PokemonData` do katalogu projektu (jest w `.gitignore`).

## Uruchomienie

```bash
# 1. Test architektury (sekunda)
python train_pokemon.py --sanity-check

# 2. Analiza danych -> wykresy_eda/
python eda_pokemon.py "sciezka/do/PokemonData"

# 3. Próbny trening na małym podzbiorze
python train_pokemon.py --smoke-test --data-dir "sciezka/do/PokemonData"

# 4. Pełny trening
python train_pokemon.py --data-dir "sciezka/do/PokemonData" --epochs 25 --num-workers 4 --checkpoint best_model.pt

# 5. Ewaluacja zapisanego modelu na zbiorze testowym -> wyniki/
python train_pokemon.py --eval-only --checkpoint best_model.pt --data-dir "sciezka/do/PokemonData"

# 6. Dashboard
streamlit run dashboard.py
```

Na komputerze bez karty NVIDIA dodaj `--allow-cpu`. Trening będzie bardzo wolny, ale sama ewaluacja (`--eval-only`) na CPU trwa kilka minut. Pozostałe opcje opisuje `python train_pokemon.py --help`.

EDA najlepiej uruchomić po pierwszym treningu albo `--eval-only`: wtedy istnieje `split_indices.json` i skrypt opisuje też podział train/val/test oraz szuka prawie-duplikatów między testem a treningiem.

Pierwsze otwarcie dashboardu trwa około 40 sekund (import PyTorcha). Przed prezentacją warto uruchomić go wcześniej.

## Dashboard

| Zakładka | Zawartość |
|---|---|
| Wyniki modelu | Metryki testowe, krzywe uczenia, opis zbioru i modelu |
| Dane (EDA) | Tabela jakości danych, rozkład etykiet (liczby i %), podział train/val/test, prawie-duplikaty, wykresy EDA |
| Analiza błędów | Najsłabsze klasy, precision/recall, macierz pomyłek, pary pomyłek, galeria błędnych zdjęć |
| Wnętrze modelu | Interaktywna mapa t-SNE embeddingów modelu, rozkład pewności z progiem z walidacji, kandydaci na błędne etykiety |
| Rozpoznawanie na żywo | Wgranie zdjęcia, top 5, czas predykcji i mapa Grad-CAM dla wybranej klasy |

Próg pewności (poniżej którego wynik jest oznaczany jako niepewny) jest dobierany na zbiorze walidacyjnym: to najniższy próg, przy którym predykcje powyżej niego są poprawne w co najmniej 90%. Zbiór testowy służy tylko do sprawdzenia tej decyzji.

## Pliki wynikowe

| Plik | Zawartość |
|---|---|
| `wyniki/metrics.json` | Test Loss, Top-1, Top-5, Macro F1, próg pewności z walidacji |
| `wyniki/embeddingi_testowe.csv` | Współrzędne t-SNE embeddingów modelu z pewnością predykcji |
| `wyniki/tsne_embeddingi.png` | Mapa t-SNE: klasy i położenie błędów |
| `wyniki/historia_treningu.json` | Metryki z każdej epoki |
| `wyniki/raport_klas.csv` | Precision, Recall i F1 każdego Pokémona |
| `wyniki/pomylki.csv` | Pary pomyłek, np. Raichu → Pikachu |
| `wyniki/macierz_pomylek.png` | Macierz pomyłek: pełna i najczęściej mylone klasy |
| `wyniki/najslabsze_klasy.png` | 20 najsłabiej rozpoznawanych Pokémonów |
| `wykresy_treningu.png` | Krzywe straty i dokładności |
| `wykresy_eda/` | Wykresy z analizy danych |
| `wykresy_eda/jakosc_danych.csv` | Problemy z danymi: liczba, sposób weryfikacji, decyzja |
| `wykresy_eda/problematyczne_pliki.csv` | Konkretne pliki: uszkodzone, duplikaty, bardzo małe |
| `wykresy_eda/podzial_klas.csv` | Liczba zdjęć każdej klasy w train/val/test |
| `wykresy_eda/podejrzane_duplikaty.csv` | Prawie-duplikaty test ↔ train (dHash) do ręcznego sprawdzenia |

Nie są wersjonowane: dane, modele (`*.pt`), `split_indices.json` i `wyniki/predykcje_testowe.csv`. Dwa ostatnie pliki zawierają ścieżki do zdjęć na dysku i powstają ponownie po uruchomieniu skryptów.

## Ograniczenia

- Model zawsze wskazuje któregoś ze 149 Pokémonów, także dla zdjęć, na których żadnego nie ma. Dashboard oznacza wtedy wynik jako niepewny, jeśli pewność jest poniżej progu.
- Widoczne jest przeuczenie: około 95% dokładności na zbiorze treningowym wobec 78% na testowym.
- Najczęstsze błędy dotyczą wizualnie podobnych Pokémonów, zwłaszcza kolejnych ewolucji.

Zbiór danych pochodzi z Kaggle i nie jest częścią repozytorium. Pokémon i nazwy postaci są znakami towarowymi Nintendo / Game Freak / The Pokémon Company. Projekt ma charakter wyłącznie edukacyjny.