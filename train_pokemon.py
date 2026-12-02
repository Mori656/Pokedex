"""
Projekt: Klasyfikacja Pokemonów I generacji (149 klas)
Model: ResNet-18 trenowany od podstaw (From Scratch)
Przedmiot: Sieci neuronowe i uczenie głębokie – Akademia Tarnowska (2026)
Autor: Marcel Nosek i Konrad Jasiński

Skrypt realizuje wymagania projektu (Etapy 1-4 oraz Wymagane rezultaty z pkt 5):
1. Podział Train / Val / Test (70% / 15% / 15%) ze stratyfikacją i deduplikacją SHA-256.
2. Własna implementacja ResNet-18 z losową inicjalizacją wag (Kaiming He).
3. Preprocessing: obsługa przezroczystości (alfa na białe tło) + Letterbox 224x224.
4. Augmentacja w locie wyłącznie dla zbioru treningowego.
5. Pętla treningowa: AdamW, CosineAnnealingLR, Early Stopping, zapis best_model.pt.
6. Ewaluacja na zbiorze testowym: Top-1 Accuracy, Top-5 Accuracy, Macro F1.
7. Automatyczne generowanie wykresów uczenia (wykresy_treningu.png).
8. Próg pewności dobierany na zbiorze walidacyjnym i mapa t-SNE embeddingów modelu (zbiór testowy).

Trening domyślnie wymaga karty NVIDIA (CUDA) i działa w trybie bezpiecznym
(limit VRAM, limit obciążenia, nadzór temperatury) - szczegóły w gpu_guard.py
oraz w Instrukcja_Testow_i_Treningu.md.

Tryby uruchomienia:
    # 1. Szybki test samej architektury (Sanity Check: kształt tensora, brak NaN, parametry):
    python train_pokemon.py --sanity-check

    # 2. Próbny trening (Smoke Test: 1 epoka na małym podzbiorze, test pipeline'u):
    python train_pokemon.py --smoke-test --data-dir ./PokemonData

    # 3. Pełny trening docelowy:
    python train_pokemon.py --data-dir ./PokemonData --epochs 25 --batch-size 32

    # 4. Ewaluacja gotowego modelu na zbiorze testowym:
    python train_pokemon.py --eval-only --checkpoint best_model.pt --data-dir ./PokemonData
"""

import os
import sys
import csv
import json
import time
import hashlib
import argparse
from datetime import datetime
from pathlib import Path
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import f1_score, precision_recall_fscore_support, confusion_matrix

from gpu_guard import GPUGuard, GPUSafetyError, NO_CUDA_MESSAGE, add_gpu_safety_args, config_from_args
from preprocessing import BG_COLOR, TARGET_SIZE, letterbox_image


# ==============================================================================
# 1. ARCHITEKTURA MODELU: ResNet-18 OD PODSTAW (FROM SCRATCH)
# ==============================================================================

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes)
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = self.relu(out)
        return out


class ResNet18Pokemon(nn.Module):
    """
    ResNet-18 dostosowany do klasyfikacji 149 klas Pokemonów.
    Zawiera:
      - Wejściowy splot 7x7 (stride 2) + MaxPool 3x3
      - 4 warstwy rezydualne BasicBlock (64, 128, 256, 512 filtrów)
      - AdaptiveAvgPool2d redukujący mapy cech do wektora [B, 512]
      - Dropout (p=0.3) zabezpieczający przed przeuczeniem
      - Warstwę liniową [512 -> 149] zwracającą nieprzetworzone logity
    """
    def __init__(self, num_classes=149, dropout_p=0.3):
        super(ResNet18Pokemon, self).__init__()
        self.in_planes = 64

        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=dropout_p)
        self.fc = nn.Linear(512, num_classes)

        self._initialize_weights()

    def _make_layer(self, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlock(self.in_planes, planes, s))
            self.in_planes = planes * BasicBlock.expansion
        return nn.Sequential(*layers)

    def _initialize_weights(self):
        """Inicjalizacja losowa Kaiming He (Normal) dla uczenia od zera."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def features(self, x):
        """Wektor cech [B, 512] sprzed klasyfikatora - embedding używany w t-SNE."""
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        return torch.flatten(x, 1)

    def classify(self, feats):
        return self.fc(self.dropout(feats))

    def forward(self, x):
        return self.classify(self.features(x))


def run_sanity_check(device=None):
    """Weryfikacja modelu przed treningiem (Etap 2 wytycznych)."""
    print("=" * 70)
    print("ETAP 2: SANITY CHECK MODELU (SPRAWDZENIE ARCHITEKTURY)")
    print("=" * 70)

    device = device or torch.device("cpu")
    print(f"Urządzenie: {device}")
    model = ResNet18Pokemon(num_classes=149, dropout_p=0.3).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Liczba wszystkich parametrów:   {total_params:,}")
    print(f"Liczba trenowalnych parametrów: {trainable_params:,}")
    print("Sposób inicjalizacji:          Kaiming He Normal (Uczenie od podstaw)")

    # Testowy przebieg w przód (Forward Pass)
    batch_size = 32
    dummy_input = torch.randn(batch_size, 3, 224, 224, device=device)
    print(f"\nGenerowanie testowego tensora wejściowego: {list(dummy_input.shape)}")

    model.eval()
    with torch.no_grad():
        output = model(dummy_input)

    print(f"Otrzymany kształt wyjścia (Logity):        {list(output.shape)}")

    assert output.shape == (batch_size, 149), f"Błąd: oczekiwano ({batch_size}, 149), otrzymano {output.shape}"
    assert not torch.isnan(output).any(), "BŁĄD: Wykryto wartości NaN w wyjściu modelu!"
    assert not torch.isinf(output).any(), "BŁĄD: Wykryto wartości Inf w wyjściu modelu!"

    # Test funkcji straty CrossEntropyLoss
    criterion = nn.CrossEntropyLoss()
    dummy_targets = torch.randint(0, 149, (batch_size,), device=device)
    loss = criterion(output, dummy_targets)
    print(f"Testowa wartość CrossEntropyLoss:          {loss.item():.4f}")
    assert not torch.isnan(loss), "BŁĄD: Strata ma wartość NaN!"

    print("\n[OK] Sanity check zakończony sukcesem! Architektura gotowa do treningu.")
    print("=" * 70)


# ==============================================================================
# 2. PRZETWARZANIE DANYCH, LETTERBOXING I DATASET
# ==============================================================================
# letterbox_image pochodzi z preprocessing.py - ten sam kod używa EDA i dashboard.

NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]

# Pliki z wynikami czytane przez dashboard.py
RESULTS_DIR = Path("wyniki")


class PokemonDataset(Dataset):
    def __init__(self, file_paths, labels, transform=None):
        self.file_paths = file_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        path = self.file_paths[idx]
        label = self.labels[idx]

        try:
            with Image.open(path) as img:
                img_boxed = letterbox_image(img)
        except Exception as e:
            # Fallback, żeby jeden zły plik nie przerwał treningu - ale zgłaszamy go,
            # bo pusty obraz z etykietą to błąd danych (EDA powinna go wcześniej wykryć).
            print(f"[OSTRZEŻENIE] Nie udało się odczytać {path}: {e} - użyto pustego obrazu.")
            img_boxed = Image.new('RGB', TARGET_SIZE, BG_COLOR)

        if self.transform:
            tensor = self.transform(img_boxed)
        else:
            tensor = transforms.ToTensor()(img_boxed)

        return tensor, label


# ==============================================================================
# 3. DEDUPLIKACJA, INDEKSOWANIE I PODZIAŁ TRAIN / VAL / TEST
# ==============================================================================

def scan_and_split_dataset(data_dir, split_save_path="split_indices.json", seed=42):
    """
    Skanuje katalog PokemonData, usuwa duplikaty SHA-256 i tworzy
    stratyfikowany podział 70% Train, 15% Val, 15% Test.
    """
    data_dir = Path(data_dir)
    class_folders = sorted([d for d in data_dir.iterdir() if d.is_dir()])
    class_names = [d.name for d in class_folders]
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}

    print(f"Znaleziono {len(class_names)} klas w: {data_dir}")

    # Jeśli zapisano już podział, wczytujemy go dla 100% powtarzalności
    if os.path.exists(split_save_path):
        print(f"Wczytywanie istniejącego podziału z pliku: {split_save_path}")
        with open(split_save_path, 'r', encoding='utf-8') as f:
            saved_split = json.load(f)
        return saved_split['train'], saved_split['val'], saved_split['test'], class_names

    print("Skanowanie plików i sprawdzanie duplikatów SHA-256...")
    hashes = {}
    valid_paths = []
    valid_labels = []
    duplicates_count = 0

    valid_exts = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}

    for folder in class_folders:
        label = class_to_idx[folder.name]
        for file in folder.iterdir():
            if file.suffix.lower() in valid_exts:
                try:
                    with open(file, 'rb') as f:
                        file_hash = hashlib.sha256(f.read()).hexdigest()
                    if file_hash in hashes:
                        duplicates_count += 1
                        continue
                    hashes[file_hash] = str(file)
                    valid_paths.append(str(file))
                    valid_labels.append(label)
                except Exception:
                    continue

    print(f"Łącznie unikalnych obrazów: {len(valid_paths):,} (odrzucono {duplicates_count} duplikatów)")

    valid_paths = np.array(valid_paths)
    valid_labels = np.array(valid_labels)

    # 1. Podział na Train (70%) i Tymczasowy (30%) ze stratyfikacją
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_idx, temp_idx = next(sss1.split(valid_paths, valid_labels))

    # 2. Podział Tymczasowego (30%) po połowie na Val (15%) i Test (15%)
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    val_sub_idx, test_sub_idx = next(sss2.split(valid_paths[temp_idx], valid_labels[temp_idx]))

    val_idx = temp_idx[val_sub_idx]
    test_idx = temp_idx[test_sub_idx]

    train_data = list(zip(valid_paths[train_idx].tolist(), valid_labels[train_idx].tolist()))
    val_data = list(zip(valid_paths[val_idx].tolist(), valid_labels[val_idx].tolist()))
    test_data = list(zip(valid_paths[test_idx].tolist(), valid_labels[test_idx].tolist()))

    print(f"Podział danych: Train = {len(train_data):,} | Val = {len(val_data):,} | Test = {len(test_data):,}")

    with open(split_save_path, 'w', encoding='utf-8') as f:
        json.dump({'train': train_data, 'val': val_data, 'test': test_data, 'classes': class_names}, f, indent=2)

    return train_data, val_data, test_data, class_names


# ==============================================================================
# 4. METRYKI, PĘTLA TRENINGOWA I EWALUACJA
# ==============================================================================

def evaluate(model, loader, criterion, device, use_amp=False, guard=None, extras=None):
    """
    Liczy stratę i metryki. Jeśli podano słownik extras, dopisuje do niego
    'pewnosc' (maks. prawdopodobieństwo softmax) i 'embeddingi' (wektory cech [N, 512]).
    """
    model.eval()
    confidences = []
    embeddings = []
    running_loss = 0.0
    all_targets = []
    all_preds = []
    correct_top1 = 0
    correct_top5 = 0
    total_samples = 0

    with torch.no_grad():
        for inputs, targets in loader:
            if guard:
                guard.step_begin()
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                feats = model.features(inputs)
                outputs = model.classify(feats)
            outputs = outputs.float()
            loss = criterion(outputs, targets)
            if extras is not None:
                confidences.extend(torch.softmax(outputs, dim=1).max(dim=1).values.cpu().numpy())
                embeddings.append(feats.float().cpu().numpy())

            running_loss += loss.item() * inputs.size(0)
            total_samples += targets.size(0)

            # Top-1
            preds = torch.argmax(outputs, dim=1)
            correct_top1 += (preds == targets).sum().item()

            # Top-5
            _, top5_preds = torch.topk(outputs, k=min(5, outputs.size(1)), dim=1)
            correct_top5 += top5_preds.eq(targets.view(-1, 1).expand_as(top5_preds)).sum().item()

            all_targets.extend(targets.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())

            if guard:
                guard.step_end()

    avg_loss = running_loss / max(1, total_samples)
    top1_acc = (correct_top1 / max(1, total_samples)) * 100.0
    top5_acc = (correct_top5 / max(1, total_samples)) * 100.0
    macro_f1 = f1_score(all_targets, all_preds, average='macro', zero_division=0)

    if extras is not None:
        extras['pewnosc'] = np.asarray(confidences, dtype=np.float32)
        extras['embeddingi'] = np.concatenate(embeddings) if embeddings else np.zeros((0, 512), np.float32)

    return avg_loss, top1_acc, top5_acc, macro_f1, all_targets, all_preds


# Docelowa dokładność dla wyników "pewnych" - próg dobieramy na walidacji, nie na teście.
TARGET_CONFIDENT_ACCURACY = 0.90


def choose_confidence_threshold(confidences, correct, target=TARGET_CONFIDENT_ACCURACY):
    """
    Najniższy próg pewności, powyżej którego dokładność na zbiorze WALIDACYJNYM
    wynosi co najmniej target. Zwraca (próg, dokładność powyżej, odsetek objętych zdjęć).
    """
    confidences = np.asarray(confidences)
    correct = np.asarray(correct, dtype=bool)
    for t in np.arange(0.05, 1.0, 0.05):
        mask = confidences >= t
        if mask.sum() >= 20 and correct[mask].mean() >= target:
            return round(float(t), 2), float(correct[mask].mean()), float(mask.mean())
    return None, None, None


def threshold_stats(confidences, correct, threshold):
    """Dokładność i pokrycie dla gotowego progu - do raportu na zbiorze testowym."""
    if threshold is None:
        return None, None
    mask = np.asarray(confidences) >= threshold
    if not mask.any():
        return None, 0.0
    return float(np.asarray(correct, dtype=bool)[mask].mean()), float(mask.mean())


NEAR_DUPLICATES_FILE = Path("wykresy_eda") / "podejrzane_duplikaty.csv"


def clean_test_metrics(test_paths, targets, preds):
    """
    Metryki na zbiorze testowym bez zdjęć, które mają prawie-duplikat w treningu
    (lista z eda_pokemon.py). Pokazuje, na ile przeciek danych zawyża wynik testowy.
    """
    if not NEAR_DUPLICATES_FILE.exists():
        return None
    with open(NEAR_DUPLICATES_FILE, encoding='utf-8-sig') as f:
        leaked = {row['Plik_testowy'] for row in csv.DictReader(f)}
    keys = [f"{Path(p).parent.name}/{Path(p).name}" for p in test_paths]
    keep = np.array([k not in leaked for k in keys])
    if keep.sum() == 0:
        return None
    targets = np.asarray(targets)[keep]
    preds = np.asarray(preds)[keep]
    return {
        'liczba_testowych': int(keep.sum()),
        'usunieto': int((~keep).sum()),
        'top1': float((targets == preds).mean() * 100),
        'macro_f1': float(f1_score(targets, preds, average='macro', zero_division=0)),
    }


def save_embedding_map(class_names, targets, preds, confidences, embeddings, seed=42):
    """
    t-SNE wektorów cech modelu (512 wymiarów, zbiór testowy). Zapisuje współrzędne
    do wyniki/embeddingi_testowe.csv (dashboard rysuje z nich interaktywny wykres) i PNG.
    """
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    if len(embeddings) < 50:
        print("Za mało próbek do t-SNE - pomijam mapę embeddingów.")
        return
    print(f"t-SNE embeddingów modelu ({len(embeddings)} zdjęć testowych)...")
    reduced = PCA(n_components=min(50, embeddings.shape[1]), random_state=seed).fit_transform(embeddings)
    xy = TSNE(n_components=2, perplexity=30, init='pca', learning_rate='auto',
              random_state=seed).fit_transform(reduced)

    targets = np.asarray(targets)
    preds = np.asarray(preds)
    with open(RESULTS_DIR / 'embeddingi_testowe.csv', 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['x', 'y', 'Prawdziwy', 'Przewidziany', 'Pewnosc', 'Poprawnie'])
        for (x, y), t, p, c in zip(xy, targets, preds, confidences):
            writer.writerow([f"{x:.3f}", f"{y:.3f}", class_names[t], class_names[p], f"{c:.4f}",
                             int(t == p)])

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    axes[0].scatter(xy[:, 0], xy[:, 1], c=targets, cmap='nipy_spectral', s=6, alpha=0.7)
    axes[0].set_title('t-SNE embeddingów modelu (kolor = prawdziwa klasa)')
    ok = targets == preds
    axes[1].scatter(xy[ok, 0], xy[ok, 1], c='#bbbbbb', s=5, alpha=0.5, label='poprawne')
    axes[1].scatter(xy[~ok, 0], xy[~ok, 1], c='#d62728', s=9, alpha=0.8, label='błędne')
    axes[1].set_title('Te same punkty: gdzie leżą błędy modelu')
    axes[1].legend(loc='upper right')
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / 'tsne_embeddingi.png', dpi=150)
    plt.close()


def train_model(data_dir, device, guard=None, use_amp=True, num_workers=None,
                epochs=25, batch_size=32, lr=3e-4, weight_decay=1e-4,
                smoke_test=False, checkpoint_path="best_model.pt"):
    use_amp = use_amp and device.type == 'cuda'
    print(f"\nUżywane urządzenie obliczeniowe: {device} | Mieszana precyzja (AMP): {'tak' if use_amp else 'nie'}")

    # 1. Wczytanie i podział danych
    train_data, val_data, test_data, class_names = scan_and_split_dataset(data_dir)

    if smoke_test:
        print("\n[TRYB SMOKE-TEST] Ograniczanie zbioru do pierwszych 160 próbek do szybkiej weryfikacji pipeline'u...")
        train_data = train_data[:128]
        val_data = val_data[:32]
        test_data = test_data[:32]
        epochs = 1

    train_paths, train_labels = zip(*train_data)
    val_paths, val_labels = zip(*val_data)
    test_paths, test_labels = zip(*test_data)

    # 2. Definicja transformacji (Augmentacja TYLKO na zbiorze treningowym)
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        # Rogi odsłonięte przy obrocie wypełniamy tym samym białym tłem co letterbox.
        transforms.RandomRotation(degrees=10, fill=BG_COLOR),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORM_MEAN, std=NORM_STD)
    ])
    eval_transform = build_eval_transform()

    train_dataset = PokemonDataset(train_paths, train_labels, transform=train_transform)
    val_dataset = PokemonDataset(val_paths, val_labels, transform=eval_transform)
    test_dataset = PokemonDataset(test_paths, test_labels, transform=eval_transform)

    if num_workers is None:
        num_workers = 2 if os.name != 'nt' and not smoke_test else 0
    loader_kwargs = make_loader_kwargs(device, batch_size, num_workers)
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)

    # 3. Model, strata, optymalizator i scheduler
    model = ResNet18Pokemon(num_classes=len(class_names), dropout_p=0.3).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': [], 'val_top5': [], 'val_f1': [], 'lr': []}
    best_val_loss = float('inf')
    best_epoch = None
    early_stopping_patience = 5
    patience_counter = 0

    print("\n" + "=" * 80)
    print(f"ROZPOCZĘCIE TRENINGU (Liczba epok: {epochs}, Batch: {batch_size}, LR: {lr})")
    print("=" * 80)

    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for step, (inputs, targets) in enumerate(train_loader, 1):
            if guard:
                guard.step_begin()
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                outputs = model(inputs)
            outputs = outputs.float()
            loss = criterion(outputs, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item() * inputs.size(0)
            preds = torch.argmax(outputs, dim=1)
            train_correct += (preds == targets).sum().item()
            train_total += targets.size(0)

            if guard:
                guard.step_end()

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        epoch_train_loss = train_loss / max(1, train_total)
        epoch_train_acc = (train_correct / max(1, train_total)) * 100.0

        val_loss, val_top1, val_top5, val_f1, _, _ = evaluate(model, val_loader, criterion, device, use_amp, guard)

        history['train_loss'].append(epoch_train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(epoch_train_acc)
        history['val_acc'].append(val_top1)
        history['val_top5'].append(val_top5)
        history['val_f1'].append(val_f1)
        history['lr'].append(current_lr)

        print(f"Epoka [{epoch:02d}/{epochs:02d}] | "
              f"Train Loss: {epoch_train_loss:.4f}, Acc: {epoch_train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f}, Top-1: {val_top1:.2f}%, Top-5: {val_top5:.2f}%, Macro-F1: {val_f1:.4f} | "
              f"LR: {current_lr:.6f}")
        if guard:
            status = guard.status_line()
            if status:
                print(f"  {status}")

        # Zapis najlepszego modelu (Early Stopping / Checkpointing)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_top1,
                'class_names': class_names
            }, checkpoint_path)
            print(f"  -> Zapisano nowy najlepszy model do: {checkpoint_path}")
        else:
            patience_counter += 1
            if patience_counter >= early_stopping_patience and not smoke_test:
                print(f"\n[Early Stopping] Brak poprawy przez {early_stopping_patience} epok. Zakończenie uczenia.")
                break

    total_duration = time.time() - start_time
    print("=" * 80)
    print(f"Trening ukończony w czasie: {total_duration / 60:.2f} minut.")

    # 4. Wykresy uczenia
    plot_training_curves(history, save_path="wykresy_treningu.png")
    save_training_history(history, best_epoch, total_duration, checkpoint_path,
                          dict(epochs=epochs, batch_size=batch_size, lr=lr, weight_decay=weight_decay),
                          smoke_test)

    # 5. Ewaluacja najlepszego modelu na zbiorze testowym
    print("\n" + "=" * 80)
    print("KOŃCOWA EWALUACJA NA ZBIORZE TESTOWYM (NAJLEPSZY CHECKPOINT)")
    print("=" * 80)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])

    final_evaluation(model, val_loader, test_loader, criterion, device, use_amp, guard,
                     class_names, test_paths, checkpoint_path, checkpoint.get('epoch'), smoke_test)


def final_evaluation(model, val_loader, test_loader, criterion, device, use_amp, guard,
                     class_names, test_paths, checkpoint_path, checkpoint_epoch, smoke_test=False):
    """
    1. Walidacja: dobór progu pewności (zbiór testowy nie bierze udziału w tej decyzji).
    2. Test: metryki, raport per klasa, pomyłki, pewność predykcji i mapa t-SNE embeddingów.
    """
    val_extras = {}
    _, _, _, _, val_targets, val_preds = evaluate(model, val_loader, criterion, device, use_amp, guard,
                                                  extras=val_extras)
    val_correct = np.asarray(val_targets) == np.asarray(val_preds)
    threshold, val_acc_above, val_coverage = choose_confidence_threshold(val_extras['pewnosc'], val_correct)

    test_extras = {}
    test_loss, test_top1, test_top5, test_f1, test_targets, test_preds = evaluate(
        model, test_loader, criterion, device, use_amp, guard, extras=test_extras)
    print_test_results(test_loss, test_top1, test_top5, test_f1)

    test_correct = np.asarray(test_targets) == np.asarray(test_preds)
    test_acc_above, test_coverage = threshold_stats(test_extras['pewnosc'], test_correct, threshold)
    threshold_info = {
        'prog': threshold,
        'kryterium': f"najniższy próg z dokładnością >= {TARGET_CONFIDENT_ACCURACY:.0%} na zbiorze walidacyjnym",
        'val_dokladnosc_powyzej': val_acc_above,
        'val_pokrycie': val_coverage,
        'test_dokladnosc_powyzej': test_acc_above,
        'test_pokrycie': test_coverage,
    }
    if threshold is None:
        print(f"Próg pewności: żaden próg nie daje {TARGET_CONFIDENT_ACCURACY:.0%} dokładności na walidacji.")
    else:
        print(f"Próg pewności (z walidacji): {threshold:.0%} | test: dokładność powyżej progu "
              f"{test_acc_above:.1%}, obejmuje {test_coverage:.1%} zdjęć")

    clean_info = clean_test_metrics(test_paths, test_targets, test_preds)
    if clean_info:
        print(f"Test bez prawie-duplikatów z treningu ({clean_info['liczba_testowych']} zdjęć): "
              f"Top-1 {clean_info['top1']:.2f}%, Macro F1 {clean_info['macro_f1']:.4f}")

    save_test_report(class_names, test_paths, test_targets, test_preds, test_loss, test_top1, test_top5,
                     test_f1, checkpoint_path, checkpoint_epoch, smoke_test,
                     confidences=test_extras['pewnosc'], threshold_info=threshold_info,
                     clean_info=clean_info)
    save_embedding_map(class_names, test_targets, test_preds, test_extras['pewnosc'], test_extras['embeddingi'])


def save_training_history(history, best_epoch, duration_s, checkpoint_path, config, smoke_test):
    RESULTS_DIR.mkdir(exist_ok=True)
    epochs = [
        {
            'epoka': i + 1,
            'train_loss': history['train_loss'][i],
            'val_loss': history['val_loss'][i],
            'train_acc': history['train_acc'][i],
            'val_acc': history['val_acc'][i],
            'val_top5': history['val_top5'][i],
            'val_f1': history['val_f1'][i],
            'lr': history['lr'][i],
        }
        for i in range(len(history['train_loss']))
    ]
    out = {
        'checkpoint': str(checkpoint_path),
        'najlepsza_epoka': best_epoch,
        'czas_treningu_min': round(duration_s / 60, 2),
        'smoke_test': smoke_test,
        'konfiguracja': config,
        'zapisano': datetime.now().isoformat(timespec='seconds'),
        'epoki': epochs,
    }
    path = RESULTS_DIR / 'historia_treningu.json'
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"Zapisano historię treningu do: {path}")


def save_test_report(class_names, test_paths, targets, preds, test_loss, test_top1, test_top5, test_f1,
                     checkpoint_path, checkpoint_epoch, smoke_test=False, confidences=None, threshold_info=None,
                     clean_info=None):
    """Zapisuje metryki testowe, wyniki per klasa, pomyłki i wykresy błędów do folderu wyniki/."""
    RESULTS_DIR.mkdir(exist_ok=True)
    targets = np.asarray(targets)
    preds = np.asarray(preds)
    labels = list(range(len(class_names)))
    if confidences is None:
        confidences = np.full(len(targets), np.nan)

    with open(RESULTS_DIR / 'predykcje_testowe.csv', 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['Sciezka', 'Prawdziwy', 'Przewidziany', 'Pewnosc'])
        for path, t, p, c in zip(test_paths, targets, preds, confidences):
            writer.writerow([path, class_names[t], class_names[p], f"{c:.4f}"])

    precision, recall, f1, support = precision_recall_fscore_support(
        targets, preds, labels=labels, zero_division=0)
    with open(RESULTS_DIR / 'raport_klas.csv', 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['Pokemon', 'Precision', 'Recall', 'F1', 'Liczba_testowych'])
        for i, name in enumerate(class_names):
            writer.writerow([name, f"{precision[i]:.4f}", f"{recall[i]:.4f}", f"{f1[i]:.4f}", int(support[i])])

    confusions = Counter((int(t), int(p)) for t, p in zip(targets, preds) if t != p)
    with open(RESULTS_DIR / 'pomylki.csv', 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['Prawdziwy', 'Przewidziany', 'Liczba', 'Procent_klasy'])
        for (t, p), count in confusions.most_common():
            share = 100.0 * count / max(1, support[t])
            writer.writerow([class_names[t], class_names[p], count, f"{share:.1f}"])

    metrics = {
        'checkpoint': str(checkpoint_path),
        'epoka_checkpointu': checkpoint_epoch,
        'liczba_testowych': int(len(targets)),
        'liczba_klas': len(class_names),
        'test_loss': test_loss,
        'top1': test_top1,
        'top5': test_top5,
        'macro_f1': test_f1,
        'prog_pewnosci': threshold_info,
        'test_bez_duplikatow': clean_info,
        'smoke_test': smoke_test,
        'zapisano': datetime.now().isoformat(timespec='seconds'),
    }
    with open(RESULTS_DIR / 'metrics.json', 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    plot_error_analysis(class_names, targets, preds, f1, support)
    print(f"Zapisano wyniki testowe do: {RESULTS_DIR}/ (metrics.json, raport_klas.csv, pomylki.csv, "
          "predykcje_testowe.csv, macierz_pomylek.png, najslabsze_klasy.png; t-SNE: embeddingi_testowe.csv)")


def plot_error_analysis(class_names, targets, preds, f1_per_class, support, zoom_classes=15, worst_n=20):
    """Wykresy błędów do sprawozdania: macierz pomyłek (pełna i przybliżona) oraz najsłabsze klasy."""
    n = len(class_names)
    cm = confusion_matrix(targets, preds, labels=list(range(n)))
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100

    # Klasy najczęściej biorące udział w pomyłkach (jako prawdziwe albo przewidziane).
    off_diag = cm.copy()
    np.fill_diagonal(off_diag, 0)
    involvement = off_diag.sum(axis=0) + off_diag.sum(axis=1)
    zoom = [i for i in np.argsort(-involvement)[:zoom_classes] if involvement[i] > 0]

    fig, axes = plt.subplots(1, 2, figsize=(20, 9), gridspec_kw={'width_ratios': [1, 1.15]})
    im = axes[0].imshow(cm_norm, cmap='viridis', vmin=0, vmax=100)
    axes[0].set_title(f'Macierz pomyłek - wszystkie {n} klas (% zdjęć klasy)')
    axes[0].set_xlabel('Klasa przewidziana (indeks)')
    axes[0].set_ylabel('Klasa prawdziwa (indeks)')
    fig.colorbar(im, ax=axes[0], fraction=0.046)

    if zoom:
        sub = cm_norm[np.ix_(zoom, zoom)].copy()
        sub_counts = cm[np.ix_(zoom, zoom)]
        np.fill_diagonal(sub, np.nan)
        im2 = axes[1].imshow(sub, cmap='Reds', vmin=0)
        names = [class_names[i] for i in zoom]
        axes[1].set_xticks(range(len(zoom)), names, rotation=60, ha='right', fontsize=9)
        axes[1].set_yticks(range(len(zoom)), names, fontsize=9)
        for r in range(len(zoom)):
            for c in range(len(zoom)):
                if r != c and sub_counts[r, c] > 0:
                    axes[1].text(c, r, int(sub_counts[r, c]), ha='center', va='center', fontsize=8)
        axes[1].set_title(f'{len(zoom)} klas najczęściej mylonych (bez trafień, liczby = zdjęcia)')
        axes[1].set_xlabel('Klasa przewidziana')
        axes[1].set_ylabel('Klasa prawdziwa')
        fig.colorbar(im2, ax=axes[1], fraction=0.046, label='% zdjęć klasy prawdziwej')
    else:
        axes[1].axis('off')
        axes[1].text(0.5, 0.5, 'Brak pomyłek', ha='center', va='center', fontsize=16)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / 'macierz_pomylek.png', dpi=150)
    plt.close()

    order = [i for i in np.argsort(f1_per_class) if support[i] > 0][:worst_n]
    fig, ax = plt.subplots(figsize=(10, max(4, 0.35 * len(order))))
    values = [f1_per_class[i] * 100 for i in order]
    ax.barh([class_names[i] for i in order], values, color=plt.cm.RdYlGn(np.array(values) / 100))
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel('F1 na zbiorze testowym (%)')
    ax.set_title(f'{len(order)} najsłabiej rozpoznawanych Pokémonów')
    ax.grid(True, axis='x', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / 'najslabsze_klasy.png', dpi=150)
    plt.close()


def build_eval_transform():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=NORM_MEAN, std=NORM_STD)
    ])


def make_loader_kwargs(device, batch_size, num_workers):
    return dict(batch_size=batch_size, num_workers=num_workers, pin_memory=device.type == 'cuda')


def print_test_results(test_loss, test_top1, test_top5, test_f1):
    print(f"Wyniki testowe (Test Set):")
    print(f"  • Test Loss:     {test_loss:.4f}")
    print(f"  • Top-1 Accuracy: {test_top1:.2f}%")
    print(f"  • Top-5 Accuracy: {test_top5:.2f}%")
    print(f"  • Macro F1-Score: {test_f1:.4f}")
    print("=" * 80)


def evaluate_checkpoint(data_dir, checkpoint_path, device, guard=None, use_amp=True,
                        num_workers=None, batch_size=32):
    """Wczytuje zapisany checkpoint i liczy metryki na zbiorze testowym z split_indices.json."""
    use_amp = use_amp and device.type == 'cuda'

    print("=" * 80)
    print(f"EWALUACJA CHECKPOINTU NA ZBIORZE TESTOWYM: {checkpoint_path}")
    print("=" * 80)

    if not os.path.exists(checkpoint_path):
        print(f"[BŁĄD] Nie znaleziono checkpointu: {checkpoint_path}")
        print("Uruchom najpierw trening albo wskaż plik argumentem --checkpoint.")
        sys.exit(1)
    if not os.path.exists(data_dir):
        print(f"[BŁĄD] Nie znaleziono katalogu z danymi: {data_dir}")
        print("Wskaż właściwą ścieżkę argumentem: --data-dir /sciezka/do/PokemonData")
        sys.exit(1)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    _, val_data, test_data, class_names = scan_and_split_dataset(data_dir)

    ckpt_classes = checkpoint.get('class_names')
    if ckpt_classes is not None and list(ckpt_classes) != list(class_names):
        print("[BŁĄD] Lista klas w checkpoincie różni się od klas w katalogu danych/podziale.")
        print("Etykiety nie pasowałyby do wyjść modelu - sprawdź --data-dir i split_indices.json.")
        sys.exit(1)

    model = ResNet18Pokemon(num_classes=len(class_names), dropout_p=0.3).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Checkpoint z epoki {checkpoint.get('epoch', '?')} "
          f"(val loss {checkpoint.get('val_loss', float('nan')):.4f}, "
          f"val Top-1 {checkpoint.get('val_acc', float('nan')):.2f}%)")

    test_paths, test_labels = zip(*test_data)
    val_paths, val_labels = zip(*val_data)
    test_dataset = PokemonDataset(test_paths, test_labels, transform=build_eval_transform())
    val_dataset = PokemonDataset(val_paths, val_labels, transform=build_eval_transform())
    if num_workers is None:
        num_workers = 2 if os.name != 'nt' else 0
    loader_kwargs = make_loader_kwargs(device, batch_size, num_workers)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)
    print(f"Obrazów walidacyjnych: {len(val_dataset):,} (dobór progu) | testowych: {len(test_dataset):,} | "
          f"Urządzenie: {device} | AMP: {'tak' if use_amp else 'nie'}")

    criterion = nn.CrossEntropyLoss()
    final_evaluation(model, val_loader, test_loader, criterion, device, use_amp, guard,
                     class_names, test_paths, checkpoint_path, checkpoint.get('epoch'))


def plot_training_curves(history, save_path="wykresy_treningu.png"):
    """Rysuje krzywe straty oraz dokładności (wymaganie pkt 5 i 6)."""
    epochs = range(1, len(history['train_loss']) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Wykres funkcji straty
    ax1.plot(epochs, history['train_loss'], 'b-o', label='Strata treningowa (Train Loss)')
    ax1.plot(epochs, history['val_loss'], 'r-s', label='Strata walidacyjna (Val Loss)')
    ax1.set_title('Krzywa funkcji straty (CrossEntropyLoss)')
    ax1.set_xlabel('Epoka')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.6)

    # Wykres dokładności
    ax2.plot(epochs, history['train_acc'], 'b-o', label='Dokładność treningowa (Train Acc)')
    ax2.plot(epochs, history['val_acc'], 'g-^', label='Dokładność walidacyjna (Val Acc)')
    ax2.set_title('Krzywa dokładności (Accuracy %)')
    ax2.set_xlabel('Epoka')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"Zapisano wykresy uczenia do: {save_path}")


# ==============================================================================
# 5. PUNKT WEJŚCIA (CLI)
# ==============================================================================

def run(args, device, guard):
    if args.sanity_check:
        run_sanity_check(device)
    elif args.eval_only:
        evaluate_checkpoint(
            data_dir=args.data_dir,
            checkpoint_path=args.checkpoint,
            device=device,
            guard=guard,
            use_amp=not args.no_amp,
            num_workers=args.num_workers,
            batch_size=args.batch_size,
        )
    else:
        if not os.path.exists(args.data_dir):
            print(f"[OSTRZEŻENIE] Nie znaleziono katalogu {args.data_dir}.")
            print("Wykonuję w zamian Sanity Check architektury ResNet-18:")
            run_sanity_check(device)
            print("\nAby uruchomić trening na rzeczywistych danych, upewnij się, że folder PokemonData istnieje,")
            print("lub wskaż właściwą ścieżkę argumentem: --data-dir /sciezka/do/PokemonData")
        else:
            train_model(
                data_dir=args.data_dir,
                device=device,
                guard=guard,
                use_amp=not args.no_amp,
                num_workers=args.num_workers,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                smoke_test=args.smoke_test,
                checkpoint_path=args.checkpoint
            )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Trening i testy modelu ResNet-18 dla Pokemonów")
    parser.add_argument('--sanity-check', action='store_true', help='Wykonaj tylko szybki test architektury i wymiarów tensorów')
    parser.add_argument('--smoke-test', action='store_true', help='Szybki próbny bieg 1 epoki na małym podzbiorze')
    parser.add_argument('--eval-only', action='store_true', help='Tylko ewaluacja zapisanego checkpointu na zbiorze testowym')
    parser.add_argument('--data-dir', type=str, default='./PokemonData', help='Ścieżka do folderu z danymi PokemonData')
    parser.add_argument('--checkpoint', type=str, default='best_model.pt', help='Ścieżka do pliku checkpointu')
    parser.add_argument('--epochs', type=int, default=25, help='Maksymalna liczba epok')
    parser.add_argument('--batch-size', type=int, default=32, help='Rozmiar batcha')
    parser.add_argument('--lr', type=float, default=3e-4, help='Początkowy Learning Rate')

    add_gpu_safety_args(parser)
    args = parser.parse_args()

    try:
        if torch.cuda.is_available():
            guard_ctx = GPUGuard(config_from_args(args))
        elif args.allow_cpu:
            print("[OSTRZEŻENIE] CUDA niedostępne - trening na CPU (użyto --allow-cpu).")
            guard_ctx = None
        else:
            raise GPUSafetyError(NO_CUDA_MESSAGE)

        if guard_ctx is not None:
            with guard_ctx as guard:
                run(args, guard.device, guard)
        else:
            run(args, torch.device("cpu"), None)
    except GPUSafetyError as e:
        print(f"\n[GPU-GUARD] {e}")
        sys.exit(2)