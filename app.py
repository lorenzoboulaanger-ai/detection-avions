import csv
import re
import time
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from PIL import Image

from pipeline import draw, load_models, predict


Image.MAX_IMAGE_PIXELS = None

EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
LOW_CONF = 0.7

st.set_page_config(
    page_title="Détection d'avions",
    page_icon="✈️",
    layout="wide",
)

st.title("✈️ Détection et classification d'avions sur images satellites")


def nat_key(value: str):
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", value)
    ]


@st.cache_resource
def get_models():
    return load_models()


def list_images(folder: str):
    folder_path = Path(folder).expanduser()

    if not folder_path.is_dir():
        return []

    image_files = [
        file
        for file in folder_path.iterdir()
        if (
            file.is_file()
            and file.suffix.lower() in EXTS
            and not file.name.startswith("._")
        )
    ]

    return sorted(
        image_files,
        key=lambda file: nat_key(file.name),
    )


@st.cache_data(show_spinner=False, max_entries=5000)
def detect(path: str, mtime: float, conf: float, _models):
    detector, classifier, classes = _models

    with Image.open(path) as source:
        image = source.convert("RGB")

    return predict(
        image,
        detector,
        classifier,
        classes,
        conf,
    )


def render(path: str, detections):
    with Image.open(path) as source:
        image = source.convert("RGB")

    return draw(image, detections)


def bar(
    dataframe,
    x,
    y,
    title,
    x_title,
    y_title,
    order=None,
):
    chart = (
        alt.Chart(dataframe)
        .mark_bar()
        .encode(
            x=alt.X(
                x,
                sort=order,
                title=x_title,
            ),
            y=alt.Y(
                y,
                title=y_title,
            ),
            tooltip=[x, y],
        )
        .properties(
            title=title,
            height=300,
        )
    )

    st.altair_chart(
        chart,
        use_container_width=True,
    )


with st.sidebar:
    st.header("Paramètres")

    folder = st.text_input(
        "Dossier d'images",
        value="dataset/images",
    )

    conf = st.slider(
        "Seuil de confiance de la détection",
        min_value=0.05,
        max_value=0.95,
        value=0.25,
        step=0.05,
    )

    delay = st.slider(
        "Délai entre deux images",
        min_value=0.5,
        max_value=10.0,
        value=2.0,
        step=0.5,
        format="%.1f seconde(s)",
    )

    loop = st.checkbox(
        "Recommencer à la fin du dossier",
        value=True,
    )


files = list_images(folder)

if not files:
    st.warning(
        f"Aucune image trouvée dans « {folder} ». "
        "Vérifiez le chemin dans la barre latérale."
    )
    st.stop()

n = len(files)

image_catalog = pd.DataFrame(
    [
        {
            "Numéro": index,
            "Nom du fichier": image_file.name,
        }
        for index, image_file in enumerate(files, start=1)
    ]
)


try:
    models = get_models()

except Exception as error:
    st.error(
        "Modèles introuvables ou impossibles à charger.\n\n"
        "Lancez d'abord `train_classifier.py` et "
        "`train_detector.py`.\n\n"
        f"Détail de l'erreur : {error}"
    )
    st.stop()


if st.session_state.get("folder") != folder:
    st.session_state.folder = folder
    st.session_state.idx = 0
    st.session_state.play = False
    st.session_state.goto_msg = ""
    st.session_state.goto_text = ""
    st.session_state.stats = None

st.session_state.setdefault("idx", 0)
st.session_state.setdefault("play", False)
st.session_state.setdefault("goto_msg", "")
st.session_state.setdefault("goto_text", "")
st.session_state.setdefault("stats", None)

st.session_state.idx = max(
    0,
    min(st.session_state.idx, n - 1),
)


def go(delta: int):
    st.session_state.idx = (
        st.session_state.idx + delta
    ) % n

    st.session_state.goto_msg = ""


def toggle_play():
    st.session_state.play = not st.session_state.play


def stop_play():
    st.session_state.play = False


def goto_image():
    query = st.session_state.get("goto_text", "").strip()

    if not query:
        st.session_state.goto_msg = (
            "Saisissez un numéro d'image."
        )
        return

    if not query.isdigit():
        st.session_state.goto_msg = (
            f"Saisissez uniquement un nombre entre 1 et {n}."
        )
        return

    image_number = int(query)

    if image_number < 1 or image_number > n:
        st.session_state.goto_msg = (
            f"Numéro invalide. Saisissez un nombre entre 1 et {n}."
        )
        return

    st.session_state.idx = image_number - 1
    st.session_state.goto_msg = ""
    st.session_state.play = False


with st.sidebar:
    st.divider()

    st.subheader("Images du dossier")

    st.metric(
        "Nombre total d'images",
        n,
    )

    with st.expander("Voir les numéros associés"):
        st.dataframe(
            image_catalog,
            hide_index=True,
            use_container_width=True,
            height=300,
        )

    st.download_button(
        "⬇️ Télécharger la liste des images",
        data=image_catalog.to_csv(
            index=False,
            encoding="utf-8",
        ),
        file_name="liste_images.csv",
        mime="text/csv",
        use_container_width=True,
    )

    st.divider()

    export_clicked = st.button(
        "💾 Analyser tout le dossier",
        on_click=stop_play,
        use_container_width=True,
    )

    if export_clicked:
        output_folder = Path("outputs")

        output_folder.mkdir(
            parents=True,
            exist_ok=True,
        )

        progress = st.progress(
            0.0,
            text="Préparation de l'analyse...",
        )

        csv_path = output_folder / "predictions.csv"

        with csv_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as csv_file:
            writer = csv.writer(csv_file)

            writer.writerow(
                [
                    "numero_image",
                    "image",
                    "xmin",
                    "ymin",
                    "xmax",
                    "ymax",
                    "label",
                    "det_conf",
                    "cls_conf",
                ]
            )

            for image_number, image_file in enumerate(
                files,
                start=1,
            ):
                detections = detect(
                    str(image_file),
                    image_file.stat().st_mtime,
                    conf,
                    models,
                )

                annotated_image = render(
                    str(image_file),
                    detections,
                )

                output_image_path = (
                    output_folder
                    / f"{image_number}_{image_file.stem}_annote.png"
                )

                annotated_image.save(output_image_path)

                for detection in detections:
                    box = [
                        round(value)
                        for value in detection["box"]
                    ]

                    writer.writerow(
                        [
                            image_number,
                            image_file.name,
                            *box,
                            detection["label"],
                            f"{detection['det_conf']:.3f}",
                            f"{detection['cls_conf']:.3f}",
                        ]
                    )

                progress.progress(
                    image_number / n,
                    text=(
                        f"Analyse de l'image "
                        f"{image_number}/{n} : "
                        f"{image_file.name}"
                    ),
                )

        progress.empty()

        st.success(
            f"{n} image(s) analysée(s). "
            f"Résultats enregistrés dans "
            f"« {output_folder.resolve()} »."
        )


tab_img, tab_catalog, tab_stats = st.tabs(
    [
        "🖼️ Image",
        "📋 Liste des images",
        "📊 Statistiques",
    ]
)


with tab_img:
    previous_col, play_col, next_col = st.columns(3)

    previous_col.button(
        "⏮ Précédente",
        on_click=go,
        args=(-1,),
        use_container_width=True,
    )

    play_col.button(
        (
            "⏸ Pause"
            if st.session_state.play
            else "▶ Lecture"
        ),
        on_click=toggle_play,
        use_container_width=True,
    )

    next_col.button(
        "Suivante ⏭",
        on_click=go,
        args=(1,),
        use_container_width=True,
    )

    with st.form(
        "image_search_form",
        clear_on_submit=False,
    ):
        search_col, search_button_col = st.columns([4, 1])

        with search_col:
            st.text_input(
                "Numéro de l'image",
                key="goto_text",
                placeholder=f"Numéro entre 1 et {n}",
                label_visibility="collapsed",
            )

        with search_button_col:
            search_submitted = st.form_submit_button(
                "🔎 Rechercher",
                use_container_width=True,
            )

    if search_submitted:
        goto_image()

    if st.session_state.goto_msg:
        st.warning(st.session_state.goto_msg)

    idx = st.session_state.idx
    image_number = idx + 1
    current_file = files[idx]

    detections = detect(
        str(current_file),
        current_file.stat().st_mtime,
        conf,
        models,
    )

    st.progress(
        image_number / n,
        text=(
            f"Image n°{image_number} sur {n} : "
            f"{current_file.name}"
        ),
    )

    image_col, information_col = st.columns([3, 1])

    annotated = render(
        str(current_file),
        detections,
    )

    image_col.image(
        annotated,
        caption=(
            f"Image n°{image_number} | "
            f"Fichier : {current_file.name} | "
            f"{len(detections)} avion(s) détecté(s)"
        ),
        use_container_width=True,
    )

    with information_col:
        st.metric(
            "Numéro de l'image",
            image_number,
        )

        st.metric(
            "Position",
            f"{image_number}/{n}",
        )

        st.metric(
            "Avions détectés",
            len(detections),
        )

        st.caption(
            f"Nom du fichier : {current_file.name}"
        )

        if detections:
            detection_table = pd.DataFrame(
                [
                    {
                        "Modèle": detection["label"],
                        "Classification": round(
                            detection["cls_conf"],
                            2,
                        ),
                        "Détection": round(
                            detection["det_conf"],
                            2,
                        ),
                    }
                    for detection in detections
                ]
            )

            st.dataframe(
                detection_table,
                hide_index=True,
                use_container_width=True,
            )

        else:
            st.info(
                "Aucun avion détecté sur cette image."
            )

    if detections:
        current_counts = (
            pd.Series(
                [
                    detection["label"]
                    for detection in detections
                ]
            )
            .value_counts()
            .rename_axis("modele")
            .reset_index(name="avions")
        )

        current_order = sorted(
            current_counts["modele"],
            key=nat_key,
        )

        bar(
            current_counts,
            "modele:N",
            "avions:Q",
            "Modèles présents sur cette image",
            "Modèle d'avion",
            "Nombre d'avions",
            current_order,
        )


with tab_catalog:
    st.subheader("Numéros associés aux images")

    catalog_search = st.text_input(
        "Rechercher dans la liste",
        placeholder="Numéro ou nom de fichier",
        key="catalog_search",
    )

    filtered_catalog = image_catalog.copy()

    if catalog_search.strip():
        search_value = catalog_search.strip().casefold()

        if search_value.isdigit():
            requested_number = int(search_value)

            filtered_catalog = filtered_catalog[
                (filtered_catalog["Numéro"] == requested_number)
                | (
                    filtered_catalog["Nom du fichier"]
                    .str.casefold()
                    .str.contains(
                        re.escape(search_value),
                        regex=True,
                    )
                )
            ]

        else:
            filtered_catalog = filtered_catalog[
                filtered_catalog["Nom du fichier"]
                .str.casefold()
                .str.contains(
                    re.escape(search_value),
                    regex=True,
                )
            ]

    st.dataframe(
        filtered_catalog,
        hide_index=True,
        use_container_width=True,
        height=500,
    )

    st.caption(
        f"{len(filtered_catalog)} image(s) affichée(s) "
        f"sur {n}."
    )


with tab_stats:
    st.caption(
        "Détection et classification sur toutes les images "
        "du dossier."
    )

    stats_key = (
        str(Path(folder).expanduser()),
        conf,
        tuple(
            (
                str(file),
                file.stat().st_mtime,
            )
            for file in files
        ),
    )

    calculate_stats = st.button(
        "📊 Calculer ou actualiser les statistiques",
        on_click=stop_play,
        use_container_width=True,
    )

    if calculate_stats:
        rows = []
        per_image = []

        progress = st.progress(
            0.0,
            text="Préparation de l'analyse...",
        )

        for image_number, image_file in enumerate(
            files,
            start=1,
        ):
            image_detections = detect(
                str(image_file),
                image_file.stat().st_mtime,
                conf,
                models,
            )

            per_image.append(len(image_detections))

            rows.extend(
                [
                    {
                        "numero_image": image_number,
                        "image": image_file.name,
                        "modele": detection["label"],
                        "det_conf": detection["det_conf"],
                        "cls_conf": detection["cls_conf"],
                    }
                    for detection in image_detections
                ]
            )

            progress.progress(
                image_number / n,
                text=(
                    f"Analyse de l'image "
                    f"{image_number}/{n} : "
                    f"{image_file.name}"
                ),
            )

        progress.empty()

        st.session_state.stats = {
            "key": stats_key,
            "rows": rows,
            "per_image": per_image,
        }

    statistics = st.session_state.get("stats")

    if (
        not statistics
        or statistics.get("key") != stats_key
    ):
        st.info(
            "Cliquez sur le bouton pour calculer "
            "les statistiques."
        )

    elif not statistics["rows"]:
        st.warning(
            "Aucun avion détecté avec le seuil actuel."
        )

    else:
        stats_df = pd.DataFrame(
            statistics["rows"]
        )

        model_order = sorted(
            stats_df["modele"].unique(),
            key=nat_key,
        )

        metric_1, metric_2, metric_3, metric_4 = st.columns(4)

        metric_1.metric(
            "Images analysées",
            len(statistics["per_image"]),
        )

        metric_2.metric(
            "Avions détectés",
            len(stats_df),
        )

        metric_3.metric(
            "Avions par image",
            (
                f"{len(stats_df) / len(statistics['per_image']):.1f}"
            ),
        )

        metric_4.metric(
            "Confiance classif. moy.",
            f"{stats_df['cls_conf'].mean():.2f}",
        )

        model_counts = (
            stats_df["modele"]
            .value_counts()
            .rename_axis("modele")
            .reset_index(name="avions")
        )

        bar(
            model_counts,
            "modele:N",
            "avions:Q",
            "Nombre d'avions détectés par modèle",
            "Modèle d'avion",
            "Nombre d'avions",
            model_order,
        )

        confidence_df = (
            stats_df
            .groupby(
                "modele",
                as_index=False,
            )["cls_conf"]
            .mean()
            .rename(
                columns={
                    "cls_conf": "confiance",
                }
            )
        )

        bar(
            confidence_df,
            "modele:N",
            "confiance:Q",
            "Confiance moyenne par modèle",
            "Modèle d'avion",
            "Confiance moyenne",
            model_order,
        )

        histogram_df = (
            pd.Series(statistics["per_image"])
            .value_counts()
            .sort_index()
            .rename_axis("avions_par_image")
            .reset_index(name="images")
        )

        bar(
            histogram_df,
            "avions_par_image:O",
            "images:Q",
            "Nombre d'avions par image",
            "Avions dans l'image",
            "Nombre d'images",
        )

        summary_table = (
            stats_df
            .groupby("modele")
            .agg(
                avions=("modele", "size"),
                confiance_moy=("cls_conf", "mean"),
                peu_sur=(
                    "cls_conf",
                    lambda values: (
                        values < LOW_CONF
                    ).mean() * 100,
                ),
            )
            .reindex(model_order)
        )

        summary_table["part_%"] = (
            summary_table["avions"]
            / summary_table["avions"].sum()
            * 100
        )

        summary_table = summary_table.round(
            {
                "confiance_moy": 3,
                "peu_sur": 1,
                "part_%": 1,
            }
        )

        summary_table = summary_table.rename(
            columns={
                "avions": "Avions",
                "confiance_moy": "Confiance moy.",
                "peu_sur": f"% classif. < {LOW_CONF}",
                "part_%": "Part (%)",
            }
        )

        st.subheader("Récapitulatif par modèle")

        st.dataframe(
            summary_table,
            use_container_width=True,
        )


if st.session_state.play:
    current_index = st.session_state.idx

    time.sleep(delay)

    if current_index + 1 < n:
        st.session_state.idx = current_index + 1

    elif loop:
        st.session_state.idx = 0

    else:
        st.session_state.play = False

    st.rerun()