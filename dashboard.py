import io
import json
from datetime import datetime
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image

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
     "Rzut histogramów kolorów. Nakładające się klasy trudno rozróżnić samym kolorem."),
]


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


def show_gallery(rows, max_images=12, per_row=6):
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
        with cols[shown % per_row]:
            st.image(thumb, caption=f"model: {r['Przewidziany']}")
        shown += 1
    if missing:
        st.caption(f"Nie znaleziono {missing} plików na dysku (ścieżki z split_indices.json).")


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
    confidence_threshold = st.slider("Próg pewności rozpoznania (%)", 10, 90, 40, 5,
                                     help="Poniżej tego progu wynik jest oznaczany jako niepewny.")
    if st.button("Odśwież dane"):
        st.cache_resource.clear()
        st.rerun()

st.title("Pokédex Deep Learning Dashboard")
st.caption("Klasyfikacja Pokémonów I generacji | ResNet-18 trenowany od podstaw")

tab_results, tab_data, tab_errors, tab_live = st.tabs(
    ["Wyniki modelu", "Dane (EDA)", "Analiza błędów", "Rozpoznawanie na żywo"])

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
    available = [p for p in EDA_PLOTS if (EDA_DIR / p[0]).exists()]
    if not available:
        st.info("Brak wykresów w `wykresy_eda/`. Uruchom: `python eda_pokemon.py \"sciezka\\do\\PokemonData\"`")
    for filename, title, description in available:
        st.subheader(title)
        st.caption(description)
        st.image(str(EDA_DIR / filename), **STRETCH)

    if class_counts is not None:
        st.subheader("Liczba zdjęć w każdej klasie")
        st.bar_chart(class_counts.set_index("Pokemon")["Liczba_Zdjec"])
        with st.expander("Pełna tabela liczebności"):
            st.dataframe(class_counts, hide_index=True, **STRETCH)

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
# ZAKŁADKA 4: ROZPOZNAWANIE NA ŻYWO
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

        if uploaded_file is not None:
            image_raw = Image.open(uploaded_file)
            image_boxed = letterbox_image(image_raw)
            input_tensor = build_eval_transform()(image_boxed).unsqueeze(0)

            with torch.no_grad():
                probs = F.softmax(model(input_tensor), dim=1)[0]
                top5_probs, top5_indices = torch.topk(probs, 5)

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