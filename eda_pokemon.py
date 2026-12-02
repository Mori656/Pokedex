"""
Projekt: Klasyfikacja Pokemonów I generacji (ResNet-18)
Skrypt: eda_pokemon.py - Eksploracyjna Analiza Danych (EDA)
Autor: Marcel Nosek
Akademia Tarnowska, Katedra Informatyki (2026)

Oczekiwana struktura folderów:
    katalog_z_projektem/
    │
    ├── eda_pokemon.py
    │
    ├── preprocessing.py   (wspólny letterbox z train_pokemon.py)
    │
    └── PokemonData/
        ├── Bulbasaur/
        │   ├── 001.jpg
        │   └── 002.png
        ├── Charmander/
        │   ├── 001.jpg
        │   └── ...
        ├── Pikachu/
        │   └── ...
        └── ... (pozostałe 149 folderów Pokémonów)

Uruchomienie:
    pip install numpy matplotlib pillow scikit-learn
    python eda_pokemon.py                              # dane w ./PokemonData
    python eda_pokemon.py "sciezka/do/PokemonData"     # dane w innym miejscu (np. cache kagglehub)

Wykresy i tabela CSV zostaną zapisane w folderze './wykresy_eda/'.
"""

import sys
import os
import csv
import json
import hashlib
import warnings
from pathlib import Path
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageChops

from preprocessing import BG_COLOR, letterbox_image

try:
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

# ==============================================================================
# 1. KONFIGURACJA ŚCIEŻEK
# ==============================================================================
# Jeśli podano ścieżkę w terminalu (np. python eda_pokemon.py "C:/dane/PokemonData"),
# użyj jej. W przeciwnym razie domyślnie szukaj folderu ./PokemonData
if len(sys.argv) > 1:
    POKEMON_DATA_DIR = Path(sys.argv[1])
else:
    POKEMON_DATA_DIR = Path("./PokemonData")

OUTPUT_DIR = Path("./wykresy_eda")
MIN_SIDE_FOR_OUTLIER = 64
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

MAX_TSNE_PER_CLASS = 6     # Maksymalna liczba próbek z jednej klasy do szybkiego t-SNE
MAX_TSNE_SAMPLES = 900     # Łączny limit próbek do t-SNE (by nie obciążać pamięci RAM)

# Podział zapisany przez train_pokemon.py - jeśli istnieje, EDA opisuje też train/val/test.
SPLIT_FILE = Path("split_indices.json")
# Prawie-duplikaty: dHash 16x16 = 256 bitów, próg odległości Hamminga (0 = identyczny odcisk).
DHASH_SIZE = 16
NEAR_DUP_MAX_DISTANCE = 14


# ==============================================================================
# 2. FUNKCJE POMOCNICZE: DESKRYPTORY
# ==============================================================================
# Letterbox (białe tło, przezroczystość na biało, BILINEAR) pochodzi z preprocessing.py,
# więc wykresy EDA pokazują dokładnie ten obraz, który dostaje model w treningu.

def extract_color_features(image, bins=8):
    """
    Wyciąga znormalizowany histogram barw RGB ze znormalizowanego obrazu.
    Pozwala na analizę przestrzeni cech (PCA / t-SNE) bez ładowania ciężkich modeli.
    """
    arr = np.asarray(letterbox_image(image).resize((64, 64)), dtype=np.uint8)
    features = []
    for channel in range(3):
        hist, _ = np.histogram(arr[:, :, channel], bins=bins, range=(0, 256))
        hist = hist.astype(np.float32)
        features.extend(hist / max(hist.sum(), 1))
    return np.asarray(features, dtype=np.float32)


def dhash(image, size=DHASH_SIZE):
    """
    Percepcyjny odcisk obrazu (difference hash, size*size bitów, zapisany jako size*size/64 liczb uint64).
    W przeciwieństwie do SHA-256 jest taki sam dla kopii o innej rozdzielczości lub kompresji.
    Białe marginesy są najpierw przycinane - inaczej małe postacie na białym tle dawałyby
    prawie identyczne odciski niezależnie od tego, co przedstawiają.
    """
    rgb = letterbox_image(image)
    bbox = ImageChops.difference(rgb, Image.new("RGB", rgb.size, BG_COLOR)).getbbox()
    if bbox:
        rgb = rgb.crop(bbox)
    gray = rgb.convert("L").resize((size + 1, size), Image.Resampling.BILINEAR)
    px = np.asarray(gray, dtype=np.int16)
    bits = (px[:, 1:] > px[:, :-1]).flatten()
    return tuple(np.frombuffer(np.packbits(bits).tobytes(), dtype=">u8").astype(np.uint64))


def find_near_duplicates(test_items, train_items, max_distance=NEAR_DUP_MAX_DISTANCE, chunk=64):
    """
    Dla każdego obrazu testowego szuka najbliższego obrazu treningowego po dHash.
    test_items / train_items: listy (ścieżka, klasa, hash). Zwraca pary o odległości <= max_distance.
    """
    if not test_items or not train_items:
        return []
    train_h = np.array([h for _, _, h in train_items], dtype=np.uint64)          # [N_train, słowa]
    pairs = []
    for start in range(0, len(test_items), chunk):
        block = test_items[start:start + chunk]
        test_h = np.array([h for _, _, h in block], dtype=np.uint64)             # [chunk, słowa]
        dist = np.bitwise_count(np.bitwise_xor(test_h[:, None, :], train_h[None, :, :])).sum(axis=2)
        nearest = dist.argmin(axis=1)
        for row, j in enumerate(nearest):
            d = int(dist[row, j])
            if d <= max_distance:
                t_path, t_cls, _ = block[row]
                r_path, r_cls, _ = train_items[j]
                pairs.append((t_path, t_cls, r_path, r_cls, d))
    return pairs


def relative_path(path):
    """Ścieżka w postaci Klasa/plik - bez lokalnych folderów (i nazwy użytkownika)."""
    p = Path(path)
    return f"{p.parent.name}/{p.name}"


def analyze_split(class_dirs, perceptual_hashes):
    """
    Jeśli istnieje split_indices.json: zapisuje liczebność klas w train/val/test
    (podzial_klas.csv) i szuka prawie-duplikatów pomiędzy zbiorem testowym a treningowym.
    Zwraca (liczności podziału albo None, lista par albo None).
    """
    if not SPLIT_FILE.exists():
        print(f"--> Brak {SPLIT_FILE} - pomijam analizę podziału (powstaje przy pierwszym treningu).")
        return None, None

    split = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    class_names = split.get("classes") or [d.name for d in class_dirs]
    rows = {name: {"Train": 0, "Val": 0, "Test": 0} for name in class_names}
    items = {"train": [], "test": []}
    for part, column in (("train", "Train"), ("val", "Val"), ("test", "Test")):
        for path, label in split[part]:
            rows[class_names[label]][column] += 1
            if part in items:
                h = perceptual_hashes.get(str(Path(path).resolve()))
                if h is not None:
                    items[part].append((path, label, h))

    with open(OUTPUT_DIR / "podzial_klas.csv", mode="w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["Pokemon", "Train", "Val", "Test"])
        for name in class_names:
            writer.writerow([name, rows[name]["Train"], rows[name]["Val"], rows[name]["Test"]])

    if not items["train"] or not items["test"]:
        print("--> Ścieżki w split_indices.json nie pasują do analizowanego folderu - pomijam prawie-duplikaty.")
        return rows, None

    print("--> Szukanie prawie-duplikatów między zbiorem testowym a treningowym (dHash)...")
    pairs = find_near_duplicates(items["test"], items["train"])
    with open(OUTPUT_DIR / "podejrzane_duplikaty.csv", mode="w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["Plik_testowy", "Klasa_testowa", "Plik_treningowy", "Klasa_treningowa",
                         "Odleglosc_Hamminga", "Ta_sama_klasa"])
        for t_path, t_cls, r_path, r_cls, d in sorted(pairs, key=lambda p: p[4]):
            writer.writerow([relative_path(t_path), class_names[t_cls], relative_path(r_path),
                             class_names[r_cls], d, "tak" if t_cls == r_cls else "nie"])

    plot_near_duplicates(pairs, class_names)
    return rows, pairs


def plot_near_duplicates(pairs, class_names, per_group=4):
    """
    Wykres 5: przykładowe pary obraz testowy - najbliższy obraz treningowy.
    Najpierw pary z tej samej klasy (przeciek), potem z różnych klas (możliwe błędne etykiety).
    """
    ordered = sorted(pairs, key=lambda p: p[4])
    same = [p for p in ordered if p[1] == p[3]][:per_group]
    different = [p for p in ordered if p[1] != p[3]][:per_group]
    shown = same + different
    if not shown:
        return
    fig, axes = plt.subplots(2, len(shown), figsize=(2.6 * len(shown), 5.6), dpi=150, squeeze=False)
    for col, (t_path, t_cls, r_path, r_cls, d) in enumerate(shown):
        for row, (path, cls, label) in enumerate(((t_path, t_cls, "TEST"), (r_path, r_cls, "TRAIN"))):
            ax = axes[row, col]
            try:
                with Image.open(path) as im:
                    ax.imshow(letterbox_image(im))
            except OSError:
                pass
            kind = "ta sama klasa" if t_cls == r_cls else "INNA KLASA"
            ax.set_title(f"{label}: {class_names[cls]}" + (f"\n{kind}, odległość {d}" if row == 0 else ""),
                         fontsize=8, color="black" if t_cls == r_cls else "#b91c1c")
            ax.axis("off")
    fig.suptitle("Prawie-duplikaty: obraz testowy (góra) i najbliższy obraz treningowy (dół). "
                 "Czerwone: różne etykiety - możliwy błąd etykiety")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "5_prawie_duplikaty.png", dpi=160)
    plt.close(fig)


# ==============================================================================
# 3. GŁÓWNA PROCEDURA ANALIZY
# ==============================================================================
def main():
    print(f"--> Sprawdzam ścieżkę do danych: {POKEMON_DATA_DIR.resolve()}")

    # Sprawdzenie czy folder PokemonData istnieje; jeśli użytkownik uruchomił
    # skrypt z poziomu wnętrza folderu PokemonData, automatycznie to wykrywamy.
    data_dir = POKEMON_DATA_DIR
    if not data_dir.is_dir():
        if Path(".").is_dir() and len([p for p in Path(".").iterdir() if p.is_dir() and p.name != "wykresy_eda"]) >= 20:
            print("--> Wykryto foldery Pokémonów bezpośrednio w bieżącym katalogu.")
            data_dir = Path(".")
        else:
            print(f"\nBŁĄD: Nie znaleziono folderu: {data_dir.resolve()}")
            print("Upewnij się, że folder 'PokemonData' znajduje się obok tego skryptu,")
            print("lub podaj ścieżkę jako argument: python eda_pokemon.py \"twoja/sciezka/do/PokemonData\"")
            sys.exit(1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Pobieramy podfoldery każdego z Pokémonów
    class_dirs = sorted([p for p in data_dir.iterdir() if p.is_dir() and not p.name.startswith(".") and p.name != "wykresy_eda"])
    if not class_dirs:
        print(f"BŁĄD: Folder {data_dir.resolve()} nie zawiera podfolderów z klasami Pokémonów.")
        sys.exit(1)

    print(f"--> Znaleziono {len(class_dirs)} podfolderów Pokémonów.")
    print("--> Trwa skanowanie i analiza jakości zdjęć...")

    counts = Counter()
    sizes = []
    ratios = []
    unreadable = []
    non_rgb = []
    small_images = []
    seen_hashes = {}
    duplicate_files = []
    sample_images = []
    features = []
    feature_labels = []
    perceptual_hashes = {}   # pełna ścieżka -> dHash (do prawie-duplikatów train/test)

    for class_id, class_dir in enumerate(class_dirs):
        pokemon_name = class_dir.name
        files = sorted([p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS])
        counts[pokemon_name] = len(files)
        tsne_count_class = 0

        for path in files:
            try:
                # Weryfikacja integralności pliku
                with Image.open(path) as check:
                    check.verify()

                # Ponowne otwarcie do odczytu danych
                with Image.open(path) as im:
                    w, h = im.size
                    mode = im.mode
                    if mode != "RGB":
                        non_rgb.append((str(path), mode))

                    sizes.append((w, h))
                    ratios.append(w / h if h else float("nan"))

                    if min(w, h) < MIN_SIDE_FOR_OUTLIER:
                        small_images.append(str(path))

                    # Wykrywanie duplikatów 1:1 za pomocą hasza SHA-256
                    digest = hashlib.sha256(path.read_bytes()).hexdigest()
                    if digest in seen_hashes:
                        duplicate_files.append((str(path), seen_hashes[digest]))
                    else:
                        seen_hashes[digest] = str(path)

                    perceptual_hashes[str(path.resolve())] = dhash(im)

                    # Próbki do podglądu letterboxingu (po 1 z pierwszych 4 klas)
                    if len(sample_images) < 4 and tsne_count_class == 0:
                        sample_images.append((pokemon_name, im.copy()))

                    # Próbki cech do wykresu t-SNE
                    if tsne_count_class < MAX_TSNE_PER_CLASS and len(features) < MAX_TSNE_SAMPLES:
                        features.append(extract_color_features(im))
                        feature_labels.append(class_id)
                        tsne_count_class += 1

            except Exception as exc:
                unreadable.append((str(path), str(exc)))

    # Zapis tabeli liczebności do CSV (liczba i udział procentowy klasy)
    total_files = max(1, sum(counts.values()))
    csv_file = OUTPUT_DIR / "liczebnosc_klas.csv"
    with open(csv_file, mode="w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["Pokemon", "Liczba_Zdjec", "Udzial_proc"])
        for name, n in sorted(counts.items(), key=lambda x: x[1], reverse=True):
            writer.writerow([name, n, f"{100 * n / total_files:.2f}"])

    # Podział train/val/test na klasę oraz prawie-duplikaty między train a test
    split_counts, near_dups = analyze_split(class_dirs, perceptual_hashes)

    # Tabela jakości danych (problem, liczba, sposób weryfikacji, decyzja)
    quality_rows = [
        ("Uszkodzone pliki (nie da się odczytać)", len(unreadable),
         "Image.verify() i ponowne otwarcie każdego pliku",
         "Pomijane w treningu" if unreadable else "Brak - nic do usunięcia"),
        ("Duplikaty identyczne (SHA-256)", len(duplicate_files),
         "Hash SHA-256 zawartości pliku",
         "Usuwane przed podziałem train/val/test (train_pokemon.py)"),
        ("Prawie-duplikaty test ↔ train (dHash)",
         len(near_dups) if near_dups is not None else "brak podziału",
         f"Odcisk dHash {DHASH_SIZE * DHASH_SIZE} bitów (po przycięciu białych marginesów), "
         f"odległość Hamminga ≤ {NEAR_DUP_MAX_DISTANCE}",
         "Do ręcznego przejrzenia (podejrzane_duplikaty.csv) - nie usuwamy automatycznie"),
        ("Obrazy nie-RGB (przezroczystość, paleta, odcienie szarości)", len(non_rgb),
         "Tryb obrazu PIL (mode)",
         "Konwersja do RGB, przezroczystość wklejana na białe tło (preprocessing.py)"),
        (f"Bardzo małe obrazy (krótszy bok < {MIN_SIDE_FOR_OUTLIER} px)", len(small_images),
         "Wymiary obrazu",
         "Zostają - letterbox powiększa je do 224×224; mogą być rozmyte"),
    ]
    with open(OUTPUT_DIR / "jakosc_danych.csv", mode="w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["Problem", "Liczba", "Sposob_weryfikacji", "Decyzja"])
        writer.writerows(quality_rows)

    # Lista konkretnych plików z problemami - pozwala odtworzyć czyszczenie
    with open(OUTPUT_DIR / "problematyczne_pliki.csv", mode="w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["Problem", "Plik", "Szczegoly"])
        for path, err in unreadable:
            writer.writerow(["uszkodzony", relative_path(path), err])
        for path, original in duplicate_files:
            writer.writerow(["duplikat SHA-256", relative_path(path), f"kopia: {relative_path(original)}"])
        for path in small_images:
            writer.writerow(["mały obraz", relative_path(path), ""])

    ordered_classes = sorted(counts.items(), key=lambda item: item[1], reverse=True)
    vals = [n for _, n in ordered_classes]

    # ==========================================================================
    # WYKRES 1: ROZKŁAD LICZEBNOŚCI KLAS
    # ==========================================================================
    print("--> Generowanie Wykresu 1: Rozkład liczebności klas...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5), dpi=150)
    ax1.bar(range(len(ordered_classes)), vals, color="#2563eb", width=0.85, alpha=0.85)
    ax1.set(title=f"Liczba zdjęć w {len(ordered_classes)} klasach Pokémonów", xlabel="Klasy Pokémonów (malejąco)", ylabel="Liczba zdjęć")
    ax1.axhline(np.mean(vals), color="#dc2626", linestyle="--", linewidth=1.5, label=f"Średnia: {np.mean(vals):.1f}")
    ax1.axhline(np.median(vals), color="#16a34a", linestyle=":", linewidth=1.5, label=f"Mediana: {np.median(vals):.1f}")
    if min(vals) >= 150:
        ax1.set_ylim(min(vals) - 20, max(vals) + 20)
    ax1.legend(loc="lower left")
    ax1.grid(axis="y", linestyle="--", alpha=0.3)

    ax2.hist(vals, bins=min(15, max(5, len(set(vals)))), color="#38bdf8", edgecolor="#0369a1", alpha=0.85)
    ax2.set(title="Histogram liczebności klas", xlabel="Liczba zdjęć w folderze Pokémona", ylabel="Liczba klas")
    ax2.grid(axis="y", linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "1_rozklad_klas.png", dpi=160)
    plt.close(fig)

    # ==========================================================================
    # WYKRES 2: WYMIARY I PROPORCJE SUROWYCH ZDJĘĆ
    # ==========================================================================
    print("--> Generowanie Wykresu 2: Wymiary i współczynniki proporcji...")
    arr_sizes = np.asarray(sizes, dtype=float)
    arr_ratios = np.asarray(ratios, dtype=float)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)

    if len(arr_sizes):
        hb = ax1.hexbin(arr_sizes[:, 0], arr_sizes[:, 1], gridsize=30, mincnt=1, cmap="Blues")
        ax1.axline((0, 0), slope=1, linestyle="--", color="#dc2626", label="Format kwadratowy 1:1")
        ax1.set(title="Wymiary oryginalnych zdjęć (Szerokość vs Wysokość)", xlabel="Szerokość (px)", ylabel="Wysokość (px)")
        ax1.legend(loc="lower right")
        fig.colorbar(hb, ax=ax1, label="Liczba zdjęć")

        ax2.hist(arr_ratios[np.isfinite(arr_ratios)], bins=25, color="#0284c7", edgecolor="#075985", alpha=0.85)
        ax2.axvline(1.0, color="#dc2626", linestyle="--", linewidth=1.5, label="Kwadrat (1.0)")
        ax2.set(title="Współczynnik proporcji (Szerokość / Wysokość)", xlabel="Aspect Ratio", ylabel="Liczba zdjęć")
        ax2.legend(loc="upper right")
        ax2.grid(axis="y", linestyle="--", alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "2_wymiary_i_proporcje.png", dpi=160)
    plt.close(fig)

    # ==========================================================================
    # WYKRES 3: PRZYKŁADY PRZETWARZANIA (LETTERBOX PADDING DO 224x224)
    # ==========================================================================
    print("--> Generowanie Wykresu 3: Przykłady zdjęć przed i po letterboxingu...")
    if sample_images:
        fig, axes = plt.subplots(len(sample_images), 2, figsize=(8, 2.6 * len(sample_images)), dpi=150)
        if len(sample_images) == 1:
            axes = np.asarray([axes])
        for row, (label, img) in enumerate(sample_images):
            axes[row, 0].imshow(img.convert("RGBA"))
            axes[row, 0].set_title(f"Oryginał z PokemonData: {label} ({img.width}×{img.height})")
            axes[row, 0].axis("off")

            padded = letterbox_image(img)
            axes[row, 1].imshow(padded)
            axes[row, 1].set_title("Po letterboxingu (Tensor: 224×224 px)")
            axes[row, 1].axis("off")

        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "3_przyklady_letterbox_224x224.png", dpi=160)
        plt.close(fig)

    # ==========================================================================
    # WYKRES 4: RZUT t-SNE / PCA PRZESTRZENI CECH BARWNYCH
    # ==========================================================================
    print("--> Generowanie Wykresu 4: Wizualizacja przestrzeni cech (PCA i t-SNE)...")
    X = np.asarray(features, dtype=np.float32)
    y = np.asarray(feature_labels)
    if len(X) >= 5:
        # Obliczenie PCA (z użyciem sklearn lub czystego numpy SVD jako fallback)
        if HAS_SKLEARN:
            pca = PCA(n_components=2, random_state=42)
            pca_xy = pca.fit_transform(X)
        else:
            X_centered = X - np.mean(X, axis=0)
            u, s, vt = np.linalg.svd(X_centered, full_matrices=False)
            pca_xy = np.dot(X_centered, vt[:2].T)

        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)
        cmap = plt.get_cmap("tab20", min(20, len(class_dirs)))

        axes[0].scatter(pca_xy[:, 0], pca_xy[:, 1], c=y, cmap=cmap, s=22, alpha=0.75)
        axes[0].set(title="Rzut PCA (analiza barw RGB)", xlabel="Główna składowa 1", ylabel="Główna składowa 2")
        axes[0].grid(True, linestyle="--", alpha=0.3)

        if HAS_SKLEARN and len(X) >= 10:
            perplexity = min(30, max(2, (len(X) - 1) // 3))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                tsne = TSNE(n_components=2, perplexity=perplexity, init="pca", learning_rate="auto", random_state=42)
                tsne_xy = tsne.fit_transform(X)
            axes[1].scatter(tsne_xy[:, 0], tsne_xy[:, 1], c=y, cmap=cmap, s=22, alpha=0.75)
            axes[1].set(title="Rzut t-SNE (podobieństwo kolorystyczne)", xlabel="Wymiar t-SNE 1", ylabel="Wymiar t-SNE 2")
        else:
            # Gdy brak sklearn lub za mało próbek: drugi rzut na wariancję barw
            axes[1].scatter(X[:, 0], X[:, 8], c=y, cmap=cmap, s=22, alpha=0.75)
            axes[1].set(title="Korelacja barw (Kanał Czerwony vs Zielony)", xlabel="Intensywność czerwieni", ylabel="Intensywność zieleni")

        axes[1].grid(True, linestyle="--", alpha=0.3)
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "4_pca_tsne_przestrzen_cech.png", dpi=160)
        plt.close(fig)

    # ==========================================================================
    # PODSUMOWANIE W KONSOLI
    # ==========================================================================
    total_imgs = sum(counts.values())
    print("\n" + "="*70)
    print("PODSUMOWANIE ANALIZY EDA:")
    print(f"• Folder źródłowy:            {data_dir.resolve()}")
    print(f"• Liczba znalezionych klas:    {len(class_dirs)}")
    print(f"• Łączna liczba zdjęć:        {total_imgs}")
    print(f"• Średnia zdjęć na klasę:     {np.mean(vals):.1f}")
    print(f"• Min / Max w klasach:        {min(vals)} / {max(vals)}")
    print(f"• Uszkodzone pliki (do kosza):{len(unreadable)}")
    print(f"• Pliki z przezroczystością:  {len(non_rgb)}")
    print(f"• Wykryte duplikaty SHA-256:  {len(duplicate_files)}")
    print(f"• Małe obrazy (<{MIN_SIDE_FOR_OUTLIER} px):     {len(small_images)}")
    if near_dups is not None:
        same = sum(1 for p in near_dups if p[1] == p[3])
        print(f"• Prawie-duplikaty test↔train: {len(near_dups)} (w tej samej klasie: {same})")
    print(f"• Zapisano wykresy w:         {OUTPUT_DIR.resolve()}/")
    print(f"• Zapisano plik CSV:          {csv_file.resolve()}")
    print("="*70)


if __name__ == "__main__":
    main()