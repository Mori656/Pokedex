import io
import json
import time
from datetime import datetime
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image, UnidentifiedImageError

from preprocessing import letterbox_image
from train_pokemon import ResNet18Pokemon, build_eval_transform

RESULTS_DIR = Path("wyniki")
EDA_DIR = Path("wykresy_eda")
TRAINING_PLOT = Path("wykresy_treningu.png")
DATA_HINT = "--data-dir \"sciezka\\do\\PokemonData\""

# Nowsze Streamlity zastąpiły use_container_width parametrem width="stretch".
STRETCH = (dict(width="stretch") if tuple(int(x) for x in st.__version__.split(".")[:2]) >= (1, 50)
           else dict(use_container_width=True))

EDA_PLOTS = [
    ("1_rozklad_klas.png", "Rozkład liczebności klas",
     "Ile zdjęć ma każdy z Pokémonów. Linie pokazują średnią i medianę."),
    ("2_wymiary_i_proporcje.png", "Wymiary i proporcje zdjęć",
     "Rozmiary oryginalnych plików oraz stosunek szerokości do wysokości. Uzasadnia letterbox zamiast rozciągania."),
    ("3_przyklady_letterbox_224x224.png", "Letterbox 224×224",
     "Ten sam obraz przed i po preprocessingu - dokładnie to dostaje model."),
    ("4_pca_tsne_przestrzen_cech.png", "Przestrzeń cech barwnych (PCA i t-SNE)",
     "Rzut histogramów kolorów (6 zdjęć z każdej klasy). Kolory na wykresie powtarzają się co 20 klas, "
     "więc liczy się ogólny obraz: klasy mocno na siebie nachodzą, sam kolor ich nie rozdziela. "
     "Mapę cech wyuczonych przez model pokazuje zakładka „Wnętrze modelu”."),
]

# Maksymalny rozmiar wgrywanego zdjęcia - większe pliki tylko spowalniają letterbox.
MAX_UPLOAD_PIXELS = 40_000_000


st.set_page_config(page_title="Pokédex AI Dashboard", layout="wide")


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def read_csv(path):
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except (OSError, ValueError):
        return None


def format_date(value):
    try:
        return datetime.fromisoformat(value).strftime("%d.%m.%Y %H:%M")
    except (TypeError, ValueError):
        return "?"


def worst_f1_chart(rep, n):
    data = rep.sort_values("F1").head(n)
    return alt.Chart(data).mark_bar().encode(
        x=alt.X("F1:Q", title="F1 na zbiorze testowym (%)", scale=alt.Scale(domain=[0, 100])),
        y=alt.Y("Pokemon:N", sort="x", title=None, axis=alt.Axis(labelOverlap=False, labelLimit=200)),
        color=alt.Color("F1:Q", scale=alt.Scale(scheme="redyellowgreen", domain=[0, 100]), legend=None),
        tooltip=["Pokemon", "F1", "Precision", "Recall", "Liczba_testowych"],
    ).properties(height=max(200, 22 * len(data)))


def precision_recall_chart(rep):
    base = alt.Chart(rep).encode(
        x=alt.X("Precision:Q", title="Precision (%)", scale=alt.Scale(domain=[0, 100])),
        y=alt.Y("Recall:Q", title="Recall (%)", scale=alt.Scale(domain=[0, 100])),
    )
    points = base.mark_circle(size=70, opacity=0.8).encode(
        color=alt.Color("F1:Q", scale=alt.Scale(scheme="redyellowgreen", domain=[0, 100]), title="F1 (%)"),
        tooltip=["Pokemon", "F1", "Precision", "Recall", "Liczba_testowych"],
    )
    labels = base.transform_filter(
        alt.FieldOneOfPredicate(field="Pokemon", oneOf=rep.sort_values("F1").head(5)["Pokemon"].tolist())
    ).mark_text(align="left", dx=6, fontSize=11).encode(text="Pokemon:N")
    return (points + labels).properties(height=440)


def confusion_heatmap(predictions, n_classes, show_diag):
    errors = predictions[predictions["Prawdziwy"] != predictions["Przewidziany"]]
    if errors.empty:
        return None
    involvement = pd.concat([errors["Prawdziwy"], errors["Przewidziany"]]).value_counts()
    classes = involvement.head(n_classes).index.tolist()

    sub = predictions[predictions["Prawdziwy"].isin(classes) & predictions["Przewidziany"].isin(classes)]
    counts = sub.groupby(["Prawdziwy", "Przewidziany"]).size()
    grid = pd.MultiIndex.from_product([classes, classes], names=["Prawdziwy", "Przewidziany"])
    cells = counts.reindex(grid, fill_value=0).rename("Liczba").reset_index()
    totals = predictions["Prawdziwy"].value_counts()
    cells["Procent"] = (100 * cells["Liczba"] / cells["Prawdziwy"].map(totals)).round(1)
    if not show_diag:
        diag = cells["Prawdziwy"] == cells["Przewidziany"]
        cells.loc[diag, ["Liczba", "Procent"]] = None
    # Puste pola zostają białe, żeby kolor oznaczał tylko faktyczne pomyłki.
    cells.loc[cells["Liczba"] == 0, "Procent"] = None

    base = alt.Chart(cells).encode(
        x=alt.X("Przewidziany:N", sort=classes, title="Odpowiedź modelu",
                axis=alt.Axis(labelAngle=-50, labelOverlap=False)),
        y=alt.Y("Prawdziwy:N", sort=classes, title="Prawdziwy Pokémon", axis=alt.Axis(labelOverlap=False)),
    )
    rects = base.mark_rect(stroke="#eeeeee").encode(
        color=alt.Color("Procent:Q", scale=alt.Scale(scheme="reds"), title="% zdjęć klasy"),
        tooltip=["Prawdziwy", "Przewidziany", "Liczba", "Procent"],
    )
    text = base.transform_filter("datum.Liczba > 0").mark_text(fontSize=11).encode(text="Liczba:Q")
    size = max(320, 30 * len(classes))
    return (rects + text).properties(height=size)


def confusion_pairs_chart(confusions, n):
    data = confusions.head(n).copy()
    data["Para"] = data["Prawdziwy"] + " → " + data["Przewidziany"]
    return alt.Chart(data).mark_bar(color="#d62728").encode(
        x=alt.X("Liczba:Q", title="Liczba zdjęć testowych", axis=alt.Axis(tickMinStep=1, format="d")),
        y=alt.Y("Para:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False, labelLimit=300)),
        tooltip=["Prawdziwy", "Przewidziany", "Liczba", alt.Tooltip("Procent_klasy:Q", title="% zdjęć klasy")],
    ).properties(height=max(200, 24 * len(data)))


def show_gallery(rows, max_images=12, per_row=6, show_true=False):
    rows = rows.head(max_images)
    missing = 0
    cols = st.columns(per_row)
    shown = 0
    for _, r in rows.iterrows():
        try:
            with Image.open(r["Sciezka"]) as img:
                thumb = letterbox_image(img).resize((160, 160))
        except OSError:
            missing += 1
            continue
        caption = f"model: {r['Przewidziany']}"
        if "Pewnosc" in r and pd.notna(r["Pewnosc"]):
            caption += f" ({100 * r['Pewnosc']:.0f}%)"
        if show_true:
            caption = f"etykieta: {r['Prawdziwy']} · " + caption
        with cols[shown % per_row]:
            st.image(thumb, caption=caption)
        shown += 1
    if missing:
        st.caption(f"Nie znaleziono {missing} plików na dysku (ścieżki z split_indices.json).")


def class_share_chart(class_counts):
    data = class_counts.copy()
    if "Udzial_proc" not in data:
        data["Udzial_proc"] = (100 * data["Liczba_Zdjec"] / data["Liczba_Zdjec"].sum()).round(2)
    mean = data["Liczba_Zdjec"].mean()
    bars = alt.Chart(data).mark_bar(color="#2563eb").encode(
        x=alt.X("Pokemon:N", sort="-y", title="Pokémony (od najliczniejszego)", axis=alt.Axis(labels=False, ticks=False)),
        y=alt.Y("Liczba_Zdjec:Q", title="Liczba zdjęć"),
        tooltip=["Pokemon", alt.Tooltip("Liczba_Zdjec:Q", title="Zdjęć"), alt.Tooltip("Udzial_proc:Q", title="Udział (%)")],
    )
    rule = alt.Chart(pd.DataFrame({"y": [mean]})).mark_rule(color="#dc2626", strokeDash=[6, 4]).encode(y="y:Q")
    return (bars + rule).properties(height=300)


def split_chart(split_counts):
    data = split_counts.melt(id_vars="Pokemon", value_vars=["Train", "Val", "Test"],
                             var_name="Zbiór", value_name="Zdjęć")
    return alt.Chart(data).mark_bar().encode(
        x=alt.X("Pokemon:N", sort=alt.EncodingSortField("Zdjęć", op="sum", order="descending"),
                title="Pokémony", axis=alt.Axis(labels=False, ticks=False)),
        y=alt.Y("Zdjęć:Q", stack="normalize", title="Udział zbioru", axis=alt.Axis(format="%")),
        color=alt.Color("Zbiór:N", sort=["Train", "Val", "Test"],
                        scale=alt.Scale(range=["#2563eb", "#f59e0b", "#16a34a"])),
        tooltip=["Pokemon", "Zbiór", "Zdjęć"],
    ).properties(height=260)


def confidence_chart(data, threshold):
    data = data.assign(Wynik=np.where(data["Poprawnie"] == 1, "poprawna", "błędna"),
                       Pewnosc_proc=100 * data["Pewnosc"])
    bars = alt.Chart(data).mark_bar(opacity=0.75).encode(
        x=alt.X("Pewnosc_proc:Q", bin=alt.Bin(step=5), title="Pewność modelu (%)"),
        y=alt.Y("count():Q", title="Liczba zdjęć testowych", stack=None),
        color=alt.Color("Wynik:N", scale=alt.Scale(domain=["poprawna", "błędna"], range=["#16a34a", "#dc2626"]),
                        title="Predykcja"),
    )
    layers = [bars]
    if threshold is not None:
        layers.append(alt.Chart(pd.DataFrame({"x": [100 * threshold]})).mark_rule(
            color="black", strokeDash=[6, 4], size=2).encode(x="x:Q"))
    return alt.layer(*layers).properties(height=320)


def embedding_chart(emb, highlight):
    data = emb.assign(Wynik=np.where(emb["Poprawnie"] == 1, "poprawna", "błędna"),
                      Wybrany=emb["Prawdziwy"] == highlight)
    tooltip = ["Prawdziwy", "Przewidziany", alt.Tooltip("Pewnosc:Q", format=".0%")]
    base = alt.Chart(data).encode(x=alt.X("x:Q", axis=None), y=alt.Y("y:Q", axis=None), tooltip=tooltip)
    background = base.transform_filter("!datum.Wybrany").mark_circle(size=12, opacity=0.35).encode(
        color=alt.Color("Wynik:N", scale=alt.Scale(domain=["poprawna", "błędna"], range=["#9ca3af", "#dc2626"]),
                        title="Predykcja"))
    chosen = base.transform_filter("datum.Wybrany").mark_point(size=70, filled=True, color="#2563eb",
                                                              opacity=0.95, shape="diamond")
    return (background + chosen).properties(height=520).interactive()


def grad_cam(model, input_tensor, class_idx):
    """
    Grad-CAM dla ostatniego bloku rezydualnego (layer4[-1], mapy 7x7).
    Wagi kanałów = średni gradient logitu klasy, mapa = ReLU(suma wag * aktywacje),
    przeskalowana do 224x224 i znormalizowana do 0-1 (to nie jest prawdopodobieństwo).
    """
    store = {}

    def forward_hook(_module, _inputs, output):
        store["activations"] = output
        output.register_hook(lambda grad: store.__setitem__("gradients", grad))

    handle = model.layer4[-1].register_forward_hook(forward_hook)
    try:
        with torch.enable_grad():
            logits = model(input_tensor)
            model.zero_grad(set_to_none=True)
            logits[0, class_idx].backward()
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)

    activations = store["activations"][0].detach()
    weights = store["gradients"][0].mean(dim=(1, 2))
    cam = F.relu((weights[:, None, None] * activations).sum(dim=0))
    cam = F.interpolate(cam[None, None], size=input_tensor.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    peak = cam.max()
    return (cam / peak if peak > 0 else cam).numpy()


def cam_overlay(image, cam, alpha=0.45):
    heat = Image.fromarray((colormaps["jet"](cam)[:, :, :3] * 255).astype(np.uint8))
    return heat, Image.blend(image.convert("RGB"), heat, alpha)


def open_upload(uploaded_file):
    """Wczytuje wgrany plik i zwraca (obraz, komunikat błędu)."""
    try:
        image = Image.open(uploaded_file)
        if image.width * image.height > MAX_UPLOAD_PIXELS:
            return None, f"Zdjęcie jest za duże ({image.width}×{image.height} px). Zmniejsz je i spróbuj ponownie."
        image.load()
        return image, None
    except UnidentifiedImageError:
        return None, "Tego pliku nie da się odczytać jako obrazu. Wgraj zdjęcie JPG, PNG lub WEBP."
    except (OSError, ValueError, Image.DecompressionBombError) as e:
        return None, f"Plik jest uszkodzony albo niekompletny ({e})."


@st.cache_resource
def count_parameters(num_classes):
    model = ResNet18Pokemon(num_classes=num_classes)
    return sum(p.numel() for p in model.parameters())


@st.cache_resource
def load_trained_model(checkpoint_path, modified_time):
    # Plik czytamy do pamięci i od razu zamykamy, żeby dashboard nie blokował
    # checkpointu na Windowsie (trening musi móc go nadpisać).
    data = io.BytesIO(Path(checkpoint_path).read_bytes())
    # Model działa na CPU, żeby nie zabierać pamięci karty trwającemu treningowi.
    checkpoint = torch.load(data, map_location="cpu")
    class_names = checkpoint.get("class_names")
    model = ResNet18Pokemon(num_classes=len(class_names) if class_names else 149)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, class_names, checkpoint.get("epoch")


metrics = read_json(RESULTS_DIR / "metrics.json")
history = read_json(RESULTS_DIR / "historia_treningu.json")
class_report = read_csv(RESULTS_DIR / "raport_klas.csv")
confusions = read_csv(RESULTS_DIR / "pomylki.csv")
predictions = read_csv(RESULTS_DIR / "predykcje_testowe.csv")
class_counts = read_csv(EDA_DIR / "liczebnosc_klas.csv")
data_quality = read_csv(EDA_DIR / "jakosc_danych.csv")
split_counts = read_csv(EDA_DIR / "podzial_klas.csv")
near_duplicates = read_csv(EDA_DIR / "podejrzane_duplikaty.csv")
embeddings = read_csv(RESULTS_DIR / "embeddingi_testowe.csv")

threshold_info = (metrics or {}).get("prog_pewnosci") or {}
validated_threshold = threshold_info.get("prog")
default_threshold = int(min(90, max(10, round(100 * validated_threshold / 5) * 5))) if validated_threshold else 40

checkpoints = sorted(p.name for p in Path(".").glob("*.pt"))
default_checkpoint = next((c for c in ("model_nowy.pt", "best_model.pt") if c in checkpoints),
                          checkpoints[0] if checkpoints else None)

with st.sidebar:
    st.header("Ustawienia")
    if checkpoints:
        checkpoint_name = st.selectbox("Model do rozpoznawania", checkpoints,
                                       index=checkpoints.index(default_checkpoint))
    else:
        checkpoint_name = None
        st.info("Brak plików .pt w folderze projektu.")
    confidence_threshold = st.slider(
        "Próg pewności rozpoznania (%)", 10, 90, default_threshold, 5,
        help="Poniżej tego progu wynik jest oznaczany jako niepewny. "
             + (f"Domyślna wartość {default_threshold}% została dobrana na zbiorze walidacyjnym."
                if validated_threshold else "Domyślnie 40% - próg z walidacji pojawi się po --eval-only."))
    if st.button("Odśwież dane"):
        st.cache_resource.clear()
        st.rerun()

st.title("Pokédex Deep Learning Dashboard")
st.caption("Klasyfikacja Pokémonów I generacji | ResNet-18 trenowany od podstaw")

tab_results, tab_data, tab_errors, tab_inside, tab_live = st.tabs(
    ["Wyniki modelu", "Dane (EDA)", "Analiza błędów", "Wnętrze modelu", "Rozpoznawanie na żywo"])

# -------------------------------------------------------------
# ZAKŁADKA 1: WYNIKI MODELU
# -------------------------------------------------------------
with tab_results:
    st.header("Wyniki na zbiorze testowym")
    if metrics:
        if metrics.get("smoke_test"):
            st.warning("Te wyniki pochodzą ze smoke testu (kilkadziesiąt obrazów), a nie z pełnej ewaluacji.")
        metrics_ckpt = Path(metrics.get("checkpoint", "")).name
        if checkpoint_name and metrics_ckpt and metrics_ckpt != checkpoint_name:
            st.info(f"Wyniki dotyczą modelu `{metrics_ckpt}`, a w panelu bocznym wybrano `{checkpoint_name}`. "
                    f"Aby je przeliczyć: `python train_pokemon.py --eval-only --checkpoint {checkpoint_name} {DATA_HINT}`")

        num_classes = metrics.get("liczba_klas", 149)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Top-1 Accuracy", f"{metrics['top1']:.2f}%",
                  help=f"Losowy wybór: {100 / num_classes:.2f}%")
        c2.metric("Top-5 Accuracy", f"{metrics['top5']:.2f}%",
                  help=f"Losowy wybór: {500 / num_classes:.2f}%")
        c3.metric("Macro F1", f"{metrics['macro_f1']:.4f}",
                  help="Średnia F1 z równą wagą dla każdej klasy")
        c4.metric("Test Loss", f"{metrics['test_loss']:.4f}")
        clean = metrics.get("test_bez_duplikatow")
        if clean:
            q1, q2, q3, _ = st.columns(4)
            q1.metric("Top-1 bez prawie-duplikatów", f"{clean['top1']:.2f}%",
                      f"{clean['top1'] - metrics['top1']:+.2f} pp", delta_color="off",
                      help="Ten sam model, ale bez zdjęć testowych, które mają prawie identyczną kopię w treningu "
                           "(analiza w zakładce Dane).")
            q2.metric("Macro F1 bez prawie-duplikatów", f"{clean['macro_f1']:.4f}",
                      f"{clean['macro_f1'] - metrics['macro_f1']:+.4f}", delta_color="off")
            q3.metric("Pominięte zdjęcia testowe", clean["usunieto"],
                      f"zostało {clean['liczba_testowych']}", delta_color="off")
        st.caption(f"Zbiór testowy: {metrics.get('liczba_testowych', '?')} obrazów · "
                   f"model `{metrics_ckpt}` z epoki {metrics.get('epoka_checkpointu', '?')} · "
                   f"policzono {format_date(metrics.get('zapisano'))} · "
                   f"losowy wybór przy {num_classes} klasach to {100 / num_classes:.2f}% Top-1")
    else:
        st.info("Brak pliku `wyniki/metrics.json`. Po treningu uruchom:\n\n"
                f"`python train_pokemon.py --eval-only --checkpoint model_nowy.pt {DATA_HINT}`")

    st.divider()
    st.subheader("Krzywe uczenia")
    if history and history.get("epoki"):
        hist = pd.DataFrame(history["epoki"]).set_index("epoka")
        if history.get("smoke_test"):
            st.warning("Historia pochodzi ze smoke testu (1 epoka na małej próbce).")
        col_loss, col_acc = st.columns(2)
        with col_loss:
            st.markdown("**Strata (CrossEntropyLoss)**")
            st.line_chart(hist[["train_loss", "val_loss"]].rename(
                columns={"train_loss": "Train loss", "val_loss": "Val loss"}))
        with col_acc:
            st.markdown("**Dokładność walidacyjna i treningowa (%)**")
            st.line_chart(hist[["train_acc", "val_acc", "val_top5"]].rename(
                columns={"train_acc": "Train Top-1", "val_acc": "Val Top-1", "val_top5": "Val Top-5"}))
        col_f1, col_lr = st.columns(2)
        with col_f1:
            st.markdown("**Val Macro F1**")
            st.line_chart(hist[["val_f1"]].rename(columns={"val_f1": "Val Macro F1"}))
        with col_lr:
            st.markdown("**Learning rate (CosineAnnealing)**")
            st.line_chart(hist[["lr"]].rename(columns={"lr": "LR"}))
        cfg = history.get("konfiguracja", {})
        st.caption(f"Epok: {len(hist)} z {cfg.get('epochs', '?')} · najlepsza epoka (najniższy val loss): "
                   f"{history.get('najlepsza_epoka', '?')} · czas treningu: {history.get('czas_treningu_min', '?')} min · "
                   f"batch {cfg.get('batch_size', '?')}, lr {cfg.get('lr', '?')} · "
                   "train accuracy liczone z aktywnym Dropoutem i augmentacją")
    elif TRAINING_PLOT.exists():
        st.image(str(TRAINING_PLOT), **STRETCH)
        st.caption("Interaktywne wykresy pojawią się po treningu nową wersją train_pokemon.py "
                   "(plik wyniki/historia_treningu.json).")
    else:
        st.info("Krzywe uczenia pojawią się tutaj po zakończeniu treningu.")

    st.divider()
    st.subheader("Zbiór danych i model")
    d1, d2, d3, d4 = st.columns(4)
    if class_counts is not None:
        counts = class_counts["Liczba_Zdjec"]
        d1.metric("Liczba klas", f"{len(class_counts)}")
        d2.metric("Wszystkie zdjęcia", f"{int(counts.sum()):,}".replace(",", " "))
        d3.metric("Zdjęć na klasę", f"{int(counts.min())}–{int(counts.max())}")
        num_classes = len(class_counts)
    else:
        d1.metric("Liczba klas", "149")
        num_classes = 149
    d4.metric("Parametry ResNet-18", f"{count_parameters(num_classes):,}".replace(",", " "))
    st.caption("Podział stratyfikowany 70% / 15% / 15% z usunięciem duplikatów SHA-256.")

# -------------------------------------------------------------
# ZAKŁADKA 2: DANE (EDA)
# -------------------------------------------------------------
with tab_data:
    st.header("Eksploracyjna analiza danych")
    eda_hint = "`python eda_pokemon.py \"sciezka\\do\\PokemonData\"`"

    st.subheader("Jakość danych")
    if data_quality is not None:
        st.caption("Co sprawdziliśmy automatycznie w całym zbiorze i co z tym zrobiliśmy. "
                   "Lista konkretnych plików: `wykresy_eda/problematyczne_pliki.csv`.")
        st.dataframe(data_quality.rename(columns={"Sposob_weryfikacji": "Sposób weryfikacji"}),
                     hide_index=True, **STRETCH)
    else:
        st.info(f"Tabela jakości danych pojawi się po uruchomieniu {eda_hint}.")

    if class_counts is not None:
        st.divider()
        st.subheader("Rozkład etykiet")
        counts = class_counts.sort_values("Liczba_Zdjec", ascending=False)
        total = counts["Liczba_Zdjec"].sum()
        top, bottom = counts.iloc[0], counts.iloc[-1]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Najliczniejsza klasa", top["Pokemon"],
                  f"{int(top['Liczba_Zdjec'])} zdjęć · {100 * top['Liczba_Zdjec'] / total:.2f}%", delta_color="off")
        k2.metric("Najrzadsza klasa", bottom["Pokemon"],
                  f"{int(bottom['Liczba_Zdjec'])} zdjęć · {100 * bottom['Liczba_Zdjec'] / total:.2f}%", delta_color="off")
        k3.metric("Stosunek max / min", f"{top['Liczba_Zdjec'] / bottom['Liczba_Zdjec']:.2f}×",
                  help="Im bliżej 1, tym bardziej zbalansowany zbiór.")
        k4.metric("Udział idealnie równy", f"{100 / len(counts):.2f}%", help="100% / liczba klas")
        st.altair_chart(class_share_chart(counts), **STRETCH)
        ratio = top["Liczba_Zdjec"] / bottom["Liczba_Zdjec"]
        st.caption("Klasy posortowane od najliczniejszej, czerwona linia to średnia. "
                   + (f"Różnica między klasami jest umiarkowana ({ratio:.2f}×), dlatego nie stosujemy ważenia "
                      "funkcji straty, a jakość sprawdzamy metryką Macro F1, która daje każdej klasie tę samą wagę."
                      if ratio < 2 else
                      f"Najliczniejsza klasa ma {ratio:.1f}× więcej zdjęć niż najrzadsza - warto rozważyć "
                      "ważenie funkcji straty; Macro F1 pokazuje, czy rzadkie klasy nie są pomijane."))
        with st.expander("Pełna tabela liczebności"):
            st.dataframe(counts.rename(columns={"Liczba_Zdjec": "Zdjęć", "Udzial_proc": "Udział (%)"}),
                         hide_index=True, **STRETCH)

    st.divider()
    st.subheader("Podział Train / Val / Test")
    if split_counts is not None:
        sums = split_counts[["Train", "Val", "Test"]].sum()
        all_imgs = sums.sum()
        p1, p2, p3, p4 = st.columns(4)
        for col, name in zip((p1, p2, p3), ("Train", "Val", "Test")):
            col.metric(name, f"{int(sums[name]):,}".replace(",", " "), f"{100 * sums[name] / all_imgs:.1f}%",
                       delta_color="off")
        p4.metric("Min. zdjęć testowych na klasę", int(split_counts["Test"].min()))
        st.altair_chart(split_chart(split_counts), **STRETCH)
        st.caption("Podział stratyfikowany: każda klasa ma te same proporcje 70/15/15 w zbiorach treningowym, "
                   "walidacyjnym i testowym. Duplikaty usunięto przed podziałem, żeby ten sam plik nie trafił "
                   "jednocześnie do treningu i testu.")
        with st.expander("Liczba zdjęć każdej klasy w zbiorach"):
            st.dataframe(split_counts, hide_index=True, **STRETCH)
    else:
        st.info(f"Tabela podziału pojawi się po {eda_hint}, jeśli istnieje plik `split_indices.json` z treningu.")

    st.divider()
    st.subheader("Prawie-duplikaty między testem a treningiem")
    if near_duplicates is not None:
        n_pairs = len(near_duplicates)
        same = int((near_duplicates["Ta_sama_klasa"] == "tak").sum()) if n_pairs else 0
        test_total = int(split_counts["Test"].sum()) if split_counts is not None else None
        n1, n2, n3 = st.columns(3)
        n1.metric("Podejrzane pary", n_pairs)
        n2.metric("W tej samej klasie", same)
        if test_total:
            n3.metric("Udział zbioru testowego", f"{100 * n_pairs / test_total:.1f}%")
        st.caption("SHA-256 wykrywa tylko identyczne pliki. Ten sam obrazek zapisany w innej rozdzielczości "
                   "lub kompresji ma inny SHA-256, ale prawie taki sam odcisk percepcyjny (dHash). Takie pary "
                   "w treningu i teście mogą zawyżać wynik testowy (przeciek danych), więc je zgłaszamy "
                   "do ręcznego sprawdzenia zamiast usuwać automatycznie.")
        if (EDA_DIR / "5_prawie_duplikaty.png").exists():
            st.image(str(EDA_DIR / "5_prawie_duplikaty.png"), **STRETCH)
        if n_pairs:
            with st.expander("Lista podejrzanych par"):
                st.dataframe(near_duplicates.rename(columns={"Odleglosc_Hamminga": "Odległość Hamminga",
                                                             "Ta_sama_klasa": "Ta sama klasa"}),
                             hide_index=True, **STRETCH)
    else:
        st.info(f"Analiza prawie-duplikatów pojawi się po {eda_hint} (wymaga `split_indices.json`).")

    st.divider()
    available = [p for p in EDA_PLOTS if (EDA_DIR / p[0]).exists()]
    if not available:
        st.info(f"Brak wykresów w `wykresy_eda/`. Uruchom: {eda_hint}")
    for filename, title, description in available:
        st.subheader(title)
        st.caption(description)
        st.image(str(EDA_DIR / filename), **STRETCH)

# -------------------------------------------------------------
# ZAKŁADKA 3: ANALIZA BŁĘDÓW
# -------------------------------------------------------------
with tab_errors:
    st.header("Gdzie model się myli")
    if class_report is None:
        st.info("Brak pliku `wyniki/raport_klas.csv`. Powstaje razem z metrics.json po `--eval-only` "
                "albo po pełnym treningu.")
    else:
        rep = class_report.copy()
        for col in ("Precision", "Recall", "F1"):
            rep[col] = (rep[col] * 100).round(1)
        rep = rep[rep["Liczba_testowych"] > 0]

        col_bar, col_scatter = st.columns(2)
        with col_bar:
            st.subheader("Najsłabiej rozpoznawane Pokémony")
            st.altair_chart(worst_f1_chart(rep, 20), **STRETCH)
        with col_scatter:
            st.subheader("Precision a Recall dla każdej klasy")
            st.altair_chart(precision_recall_chart(rep), **STRETCH)
            st.caption("Prawy górny róg to klasy rozpoznawane dobrze. Niski Recall: model często nie rozpoznaje "
                       "tego Pokémona. Niska Precision: model zbyt chętnie wybiera tę klasę dla innych zdjęć.")

        st.divider()
        st.subheader("Macierz pomyłek")
        if predictions is not None and len(predictions):
            m_left, m_right = st.columns([3, 1])
            with m_right:
                n_classes = st.slider("Liczba klas na wykresie", 5, 30, 15,
                                      help="Wybierane są klasy, które najczęściej biorą udział w pomyłkach.")
                show_diag = st.checkbox("Pokaż trafienia (przekątna)", value=False)
                st.caption("Wiersz to prawdziwy Pokémon, kolumna to odpowiedź modelu. "
                           "Kolor to procent zdjęć danego Pokémona, liczba w polu to liczba zdjęć.")
            with m_left:
                heatmap = confusion_heatmap(predictions, n_classes, show_diag)
                if heatmap is None:
                    st.success("Model nie popełnił żadnej pomyłki na zbiorze testowym.")
                else:
                    st.altair_chart(heatmap, **STRETCH)
        elif (RESULTS_DIR / "macierz_pomylek.png").exists():
            st.image(str(RESULTS_DIR / "macierz_pomylek.png"), **STRETCH)
        else:
            st.info("Interaktywna macierz pojawi się po `--eval-only` nową wersją train_pokemon.py "
                    "(plik wyniki/predykcje_testowe.csv).")

        if confusions is not None and len(confusions):
            st.subheader("Najczęstsze pary pomyłek")
            st.altair_chart(confusion_pairs_chart(confusions, 15), **STRETCH)
            st.caption("Np. „Raichu → Pikachu” = zdjęcia Raichu, które model nazwał Pikachu.")

        with st.expander("Tabele: najsłabsze i najlepsze klasy, wszystkie pomyłki"):
            table = rep.rename(columns={"Precision": "Precision (%)", "Recall": "Recall (%)", "F1": "F1 (%)"})
            t1, t2 = st.columns(2)
            t1.markdown("**15 najsłabszych klas**")
            t1.dataframe(table.sort_values("F1 (%)").head(15), hide_index=True, **STRETCH)
            t2.markdown("**15 najlepszych klas**")
            t2.dataframe(table.sort_values("F1 (%)", ascending=False).head(15), hide_index=True, **STRETCH)
            if confusions is not None:
                st.markdown("**Wszystkie pomyłki**")
                st.dataframe(confusions.rename(columns={"Procent_klasy": "% zdjęć klasy"}),
                             hide_index=True, **STRETCH)

        static_plots = [p for p in ("macierz_pomylek.png", "najslabsze_klasy.png") if (RESULTS_DIR / p).exists()]
        if static_plots:
            with st.expander("Wykresy PNG do sprawozdania (folder wyniki/)"):
                for name in static_plots:
                    st.image(str(RESULTS_DIR / name), **STRETCH)

        st.divider()
        st.subheader("Szczegóły jednego Pokémona")
        names = sorted(rep["Pokemon"])
        worst_name = rep.sort_values("F1").iloc[0]["Pokemon"]
        chosen = st.selectbox("Wybierz Pokémona", names, index=names.index(worst_name),
                              help="Domyślnie wybrany jest najsłabiej rozpoznawany Pokémon.")
        row = rep[rep["Pokemon"] == chosen].iloc[0]
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("F1", f"{row['F1']:.1f}%")
        s2.metric("Precision", f"{row['Precision']:.1f}%")
        s3.metric("Recall", f"{row['Recall']:.1f}%")
        s4.metric("Zdjęć testowych", int(row["Liczba_testowych"]))
        if confusions is not None:
            mistaken_as = confusions[confusions["Prawdziwy"] == chosen].head(5)
            mistaken_from = confusions[confusions["Przewidziany"] == chosen].head(5)
            m1, m2 = st.columns(2)
            with m1:
                st.markdown(f"**{chosen} brany za:**")
                if len(mistaken_as):
                    st.dataframe(mistaken_as[["Przewidziany", "Liczba"]], hide_index=True, **STRETCH)
                else:
                    st.write("Brak pomyłek.")
            with m2:
                st.markdown(f"**Inne Pokémony brane za {chosen}:**")
                if len(mistaken_from):
                    st.dataframe(mistaken_from[["Prawdziwy", "Liczba"]], hide_index=True, **STRETCH)
                else:
                    st.write("Brak pomyłek.")

        if predictions is not None:
            wrong = predictions[(predictions["Prawdziwy"] == chosen) & (predictions["Przewidziany"] != chosen)]
            st.markdown(f"**Źle rozpoznane zdjęcia testowe: {chosen}** ({len(wrong)})")
            if len(wrong):
                show_gallery(wrong, max_images=12)
            else:
                st.write("Wszystkie zdjęcia testowe tego Pokémona zostały rozpoznane poprawnie.")

# -------------------------------------------------------------
# ZAKŁADKA 4: WNĘTRZE MODELU (EMBEDDINGI I PEWNOŚĆ)
# -------------------------------------------------------------
with tab_inside:
    eval_hint = f"`python train_pokemon.py --eval-only --checkpoint best_model.pt {DATA_HINT}`"
    st.header("Jak model widzi zdjęcia")

    st.subheader("Mapa embeddingów (t-SNE)")
    if embeddings is not None and len(embeddings):
        names = sorted(embeddings["Prawdziwy"].unique())
        default = "Pikachu" if "Pikachu" in names else names[0]
        e_left, e_right = st.columns([3, 1])
        with e_right:
            highlight = st.selectbox("Podświetl Pokémona", names, index=names.index(default))
            sub = embeddings[embeddings["Prawdziwy"] == highlight]
            st.metric("Zdjęć testowych", len(sub))
            st.metric("Trafione", f"{100 * sub['Poprawnie'].mean():.0f}%", help="Odsetek zdjęć rozpoznanych poprawnie")
            st.caption("Można przybliżać kółkiem myszy i najeżdżać na punkty.")
        with e_left:
            st.altair_chart(embedding_chart(embeddings, highlight), **STRETCH)
        st.caption("Każdy punkt to jedno zdjęcie testowe, opisane wektorem 512 cech z przedostatniej warstwy "
                   "sieci, rzutowanym na 2D metodą t-SNE (PCA do 50 wymiarów, perplexity 30, seed 42). "
                   "Zdjęcia tego samego Pokémona tworzą skupiska, czerwone punkty to błędy - często leżą na "
                   "granicy dwóch skupisk, np. kolejnych ewolucji. Odległości między dalekimi skupiskami "
                   "w t-SNE nie mają znaczenia, liczy się tylko najbliższe sąsiedztwo.")
        if (RESULTS_DIR / "tsne_embeddingi.png").exists():
            with st.expander("Wersja PNG do sprawozdania"):
                st.image(str(RESULTS_DIR / "tsne_embeddingi.png"), **STRETCH)
    else:
        st.info(f"Mapa pojawi się po ewaluacji modelu: {eval_hint}")

    st.divider()
    st.subheader("Pewność predykcji i próg")
    if embeddings is not None and len(embeddings):
        thr = validated_threshold
        st.altair_chart(confidence_chart(embeddings, thr), **STRETCH)
        if thr is not None:
            c1, c2, c3 = st.columns(3)
            c1.metric("Próg z walidacji", f"{100 * thr:.0f}%")
            if threshold_info.get("test_dokladnosc_powyzej") is not None:
                c2.metric("Test: dokładność powyżej progu", f"{100 * threshold_info['test_dokladnosc_powyzej']:.1f}%")
                c3.metric("Test: zdjęcia powyżej progu", f"{100 * threshold_info['test_pokrycie']:.1f}%")
            st.caption(f"Próg dobrano na zbiorze walidacyjnym ({threshold_info.get('kryterium', '')}). "
                       "Zbiór testowy nie brał udziału w tej decyzji - wartości testowe tylko ją sprawdzają. "
                       "Czarna linia na wykresie to próg.")
        else:
            st.caption("Żaden próg nie dał wymaganej dokładności na walidacji.")
        st.caption("Jeśli błędne predykcje (czerwone) skupiają się przy niskiej pewności, próg dobrze oddziela "
                   "wyniki wiarygodne od niepewnych - dlatego dashboard oznacza wyniki poniżej progu jako niepewne.")
    else:
        st.info(f"Wykres pojawi się po ewaluacji modelu: {eval_hint}")

    st.divider()
    st.subheader("Kandydaci na błędne etykiety")
    if predictions is not None and "Pewnosc" in predictions:
        suspicious = predictions[(predictions["Prawdziwy"] != predictions["Przewidziany"])
                                 & (predictions["Pewnosc"] >= 0.9)].sort_values("Pewnosc", ascending=False)
        st.caption("Zdjęcia testowe, przy których model jest bardzo pewny (≥ 90%) innej klasy niż etykieta. "
                   "Część to zwykłe błędy modelu, ale część może mieć złą etykietę w zbiorze danych "
                   "albo pokazywać kilka Pokémonów naraz - warto je obejrzeć ręcznie, a nie usuwać automatycznie.")
        st.metric("Liczba takich zdjęć", len(suspicious))
        if len(suspicious):
            show_gallery(suspicious, max_images=12, show_true=True)
    else:
        st.info(f"Lista pojawi się po ewaluacji modelu nową wersją skryptu: {eval_hint}")

# -------------------------------------------------------------
# ZAKŁADKA 5: ROZPOZNAWANIE NA ŻYWO
# -------------------------------------------------------------
with tab_live:
    st.header("Wgraj zdjęcie, aby rozpoznać Pokémona")
    model = None
    if checkpoint_name is None:
        st.warning("Nie znaleziono pliku modelu (.pt). Uruchom najpierw trening.")
    else:
        try:
            model, class_names, ckpt_epoch = load_trained_model(
                checkpoint_name, Path(checkpoint_name).stat().st_mtime)
            st.caption(f"Model: `{checkpoint_name}` (epoka {ckpt_epoch if ckpt_epoch is not None else '?'}), "
                       "obliczenia na CPU")
        except Exception as e:
            st.error(f"Nie udało się wczytać `{checkpoint_name}`: {e}")

    if model is not None:
        uploaded_file = st.file_uploader("Wybierz plik z Pokémonem (JPG, PNG, WEBP)...",
                                         type=["jpg", "jpeg", "png", "webp"])

        image_raw, upload_error = (None, None)
        if uploaded_file is not None:
            image_raw, upload_error = open_upload(uploaded_file)
            if upload_error:
                st.error(upload_error)

        if image_raw is not None:
            image_boxed = letterbox_image(image_raw)
            input_tensor = build_eval_transform()(image_boxed).unsqueeze(0)

            start = time.perf_counter()
            with torch.no_grad():
                probs = F.softmax(model(input_tensor), dim=1)[0]
                top5_probs, top5_indices = torch.topk(probs, 5)
            inference_ms = (time.perf_counter() - start) * 1000

            def label(idx):
                idx = int(idx)
                return class_names[idx] if class_names else f"Klasa #{idx}"

            col_img1, col_img2, col_result = st.columns([1, 1, 1.4])
            with col_img1:
                st.write("**Oryginalne zdjęcie:**")
                preview = image_raw.copy()
                preview.thumbnail((260, 260))
                st.image(preview)
            with col_img2:
                st.write("**Wejście modelu (letterbox 224×224):**")
                st.image(image_boxed, width=260)
            with col_result:
                top1_name = label(top5_indices[0])
                top1_conf = top5_probs[0].item() * 100
                if top1_conf >= confidence_threshold:
                    st.success(f"Rozpoznano: **{top1_name}** z pewnością **{top1_conf:.1f}%**")
                else:
                    st.warning(f"Niepewne: najbardziej prawdopodobny **{top1_name}** ({top1_conf:.1f}%), "
                               f"poniżej progu {confidence_threshold}%.")
                top5_df = pd.DataFrame({
                    "Pokémon": [label(i) for i in top5_indices],
                    "Prawdopodobieństwo (%)": [round(p.item() * 100, 2) for p in top5_probs],
                })
                st.dataframe(
                    top5_df, hide_index=True, **STRETCH,
                    column_config={"Prawdopodobieństwo (%)": st.column_config.ProgressColumn(
                        "Prawdopodobieństwo (%)", format="%.1f%%", min_value=0, max_value=100)},
                )
                st.caption(f"Czas predykcji: {inference_ms:.0f} ms (CPU, jedno zdjęcie)")

            st.divider()
            st.subheader("Na co patrzy model (Grad-CAM)")
            cam_options = list(range(len(top5_indices)))
            cam_choice = st.selectbox(
                "Wyjaśniana klasa", cam_options,
                format_func=lambda i: f"{label(top5_indices[i])} ({top5_probs[i].item() * 100:.1f}%)",
                help="Mapa pokazuje, które fragmenty zdjęcia najbardziej podnoszą wynik wybranej klasy.")
            cam_start = time.perf_counter()
            cam = grad_cam(model, input_tensor, int(top5_indices[cam_choice]))
            heat, overlay = cam_overlay(image_boxed, cam)
            cam_ms = (time.perf_counter() - cam_start) * 1000
            g1, g2, g3 = st.columns(3)
            g1.image(image_boxed, caption="Wejście modelu", **STRETCH)
            g2.image(heat, caption="Mapa Grad-CAM (czerwony = większy wpływ)", **STRETCH)
            g3.image(overlay, caption="Nakładka", **STRETCH)
            if cam.max() == 0:
                st.info("Mapa jest pusta: żaden obszar ostatniej warstwy nie podnosi wyniku tej klasy "
                        "(po ReLU wszystko się zeruje). Zdarza się przy klasach o niskim prawdopodobieństwie "
                        "i przy słabo wytrenowanym modelu.")
            st.caption("Grad-CAM liczy gradient wyniku wybranej klasy względem map cech ostatniego bloku sieci "
                       f"(layer4, siatka 7×7) i przeskalowuje go do 224×224 ({cam_ms:.0f} ms). Mapa jest "
                       "znormalizowana do 0-1 - pokazuje względną ważność obszarów, a nie prawdopodobieństwo. "
                       "Dobry znak: czerwień leży na Pokémonie. Zły znak: na tle lub białych pasach letterboxu - "
                       "wtedy model mógł nauczyć się skrótu zamiast cech postaci. Warto porównać mapy dla "
                       "kilku klas z listy, np. dwóch ewolucji tego samego Pokémona.")