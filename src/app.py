"""PPE Vision — dashboard Streamlit (inférence CPU + conformité PPE).

Lancer depuis la racine du projet :

    streamlit run src/app.py --server.port 8503
"""

from __future__ import annotations

import base64
import csv
import io
import sys
from pathlib import Path

import altair as alt
import cv2
import numpy as np
import streamlit as st

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from compliance import (
    ASSOCIATED,
    AMBIGUOUS,
    MISSING_VISIBLE,
    NOT_VISIBLE,
    STATUS_COMPLIANT,
    STATUS_SUSPECTED,
    STATUS_UNKNOWN,
    DrawOptions,
    assess,
    draw_compliance,
)
from inference import DEFAULT_CONFIDENCE, IMGSZ, infer_image, load_image, load_model

SAMPLES = sorted((ROOT / "data" / "images" / "test").glob("*.jpg"))
CSS_PATH = ROOT / ".streamlit" / "ppe_theme.css"
SHIELD_PATH = ROOT / "assets" / "shield.svg"

TEST_IMAGES = 90

HISTORICAL_OVERALL = {
    "Precision": 84.2,
    "Recall": 86.7,
    "mAP@50": 86.8,
    "mAP@50–95": 50.1,
}

PER_CLASS_METRICS = {
    "person": {"Precision": 81.2, "Recall": 91.1, "mAP@50": 86.3, "mAP@50–95": 54.7},
    "helmet": {"Precision": 87.3, "Recall": 91.6, "mAP@50": 90.7, "mAP@50–95": 49.6},
    "vest": {"Precision": 84.0, "Recall": 77.5, "mAP@50": 83.3, "mAP@50–95": 46.0},
}

TRAINING_CONFIG = {
    "dataset": "Construction Safety (Roboflow 100)",
    "images": 1_206,
    "annotations": 6_703,
    "epochs": 20,
    "batch": 16,
    "optimizer": "AdamW",
    "best_epoch": 18,
}

DESIGN = {
    "compliant": "#4ADE80",
    "suspected": "#FB7185",
    "unknown": "#FBBF24",
    "person": "#38BDF8",
    "helmet": "#FB923C",
    "vest": "#A78BFA",
    "accent": "#22D3EE",
}

STATUS_CHART_COLORS = {
    STATUS_COMPLIANT: DESIGN["compliant"],
    STATUS_SUSPECTED: DESIGN["suspected"],
    STATUS_UNKNOWN: DESIGN["unknown"],
}

STATUS_LABELS = {
    STATUS_COMPLIANT: "Conforme",
    STATUS_SUSPECTED: "Non-conformité suspectée",
    STATUS_UNKNOWN: "Indéterminé",
}


@st.cache_resource
def model_resource() -> dict:
    try:
        return {"model": load_model(), "error": None}
    except Exception as exc:  # noqa: BLE001 — affichage UI
        return {"model": None, "error": str(exc)}


def inject_css() -> None:
    if CSS_PATH.is_file():
        st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def shield_icon_html() -> str:
    if SHIELD_PATH.is_file():
        raw = SHIELD_PATH.read_text(encoding="utf-8").strip()
        return raw
    return (
        '<svg width="32" height="32" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">'
        '<path d="M12 2l8 4v6c0 5-3.5 9.5-8 10-4.5-.5-8-5-8-10V6z" fill="#151F32" stroke="#22D3EE"/></svg>'
    )


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def read_upload(uploaded) -> np.ndarray:
    name = Path(uploaded.name)
    if name.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        raise ValueError("Format non accepté. Utiliser JPG, JPEG ou PNG.")
    data = np.frombuffer(uploaded.getvalue(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Image illisible.")
    return image


def init_session_state() -> None:
    defaults = {
        "analysis": None,
        "cold_start_ms": None,
        "inference_run_count": 0,
        "upload_key": 0,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def source_signature(uploaded, sample_name: str | None) -> str | None:
    if uploaded is not None:
        digest = base64.b16encode(uploaded.getvalue()[:8192]).decode("ascii")
        return f"upload:{uploaded.name}:{digest}"
    if sample_name:
        return f"sample:{sample_name}"
    return None


def record_inference_timing(elapsed_ms: float) -> None:
    st.session_state.inference_run_count += 1
    if st.session_state.inference_run_count == 1:
        st.session_state.cold_start_ms = elapsed_ms
    st.session_state.last_inference_ms = elapsed_ms


def count_by_class(detections) -> dict[str, int]:
    counts = {"person": 0, "helmet": 0, "vest": 0}
    for detection in detections:
        if detection.class_name in counts:
            counts[detection.class_name] += 1
    return counts


def altair_dark() -> alt.theme.Theme:
    return {
        "config": {
            "background": "#151F32",
            "view": {"stroke": None},
            "axis": {
                "labelColor": "#CBD5E1",
                "titleColor": "#94A3B8",
                "gridColor": "#29364B",
                "domainColor": "#29364B",
            },
            "legend": {"labelColor": "#CBD5E1", "titleColor": "#94A3B8"},
            "title": {"color": "#F8FAFC"},
        }
    }


try:
    alt.themes.register("ppe_dark", altair_dark)
except Exception:  # noqa: BLE001 — thème déjà enregistré au hot-reload
    pass
alt.themes.enable("ppe_dark")


def build_donut_chart(counts: dict[str, int], n_persons: int) -> alt.Chart | None:
    if n_persons == 0:
        return None
    rows = [
        {"statut": STATUS_LABELS[key], "nombre": counts[key], "cle": key}
        for key in (STATUS_COMPLIANT, STATUS_SUSPECTED, STATUS_UNKNOWN)
        if counts[key] > 0
    ]
    if not rows:
        return None
    rate = 100.0 * counts[STATUS_COMPLIANT] / n_persons
    arc = (
        alt.Chart(alt.Data(values=rows))
        .mark_arc(innerRadius=72, outerRadius=112)
        .encode(
            theta=alt.Theta("nombre:Q"),
            color=alt.Color(
                "cle:N",
                scale=alt.Scale(domain=list(STATUS_CHART_COLORS.keys()), range=list(STATUS_CHART_COLORS.values())),
                legend=alt.Legend(title="Statut"),
            ),
            tooltip=[alt.Tooltip("statut:N"), alt.Tooltip("nombre:Q")],
        )
    )
    center = (
        alt.Chart(alt.Data(values=[{"pct": f"{rate:.0f}%"}]))
        .mark_text(size=26, fontWeight="bold", color="#F8FAFC")
        .encode(text=alt.Text("pct:N"))
    )
    return (arc + center).properties(height=300)


def build_detection_bar_chart(class_counts: dict[str, int]) -> alt.Chart:
    labels = {"person": "Personnes", "helmet": "Casques", "vest": "Gilets"}
    colors = {"person": DESIGN["person"], "helmet": DESIGN["helmet"], "vest": DESIGN["vest"]}
    rows = [{"classe": labels[k], "nombre": class_counts[k], "cle": k} for k in labels]
    bars = (
        alt.Chart(alt.Data(values=rows))
        .mark_bar(height=22, cornerRadiusEnd=6)
        .encode(
            y=alt.Y("classe:N", sort="-x", title=None),
            x=alt.X("nombre:Q", title="Nombre", scale=alt.Scale(nice=False, padding=0.2)),
            color=alt.Color(
                "cle:N",
                scale=alt.Scale(domain=list(colors.keys()), range=list(colors.values())),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("classe:N", title="Classe"),
                alt.Tooltip("nombre:Q", title="Nombre"),
            ],
        )
    )
    labels_layer = (
        alt.Chart(alt.Data(values=rows))
        .mark_text(align="left", baseline="middle", color="#F8FAFC", fontSize=12, dx=6)
        .encode(
            y=alt.Y("classe:N", sort="-x"),
            x=alt.X("nombre:Q"),
            text=alt.Text("nombre:Q"),
        )
    )
    return (bars + labels_layer).properties(height=180)


def build_class_comparison_chart() -> alt.Chart:
    metric_labels = {
        "Precision": "Precision",
        "Recall": "Recall",
        "mAP@50": "mAP@50",
        "mAP@50–95": "mAP@50–95",
    }
    rows = []
    class_labels = {"person": "Person", "helmet": "Helmet", "vest": "Vest"}
    for key, label in class_labels.items():
        for metric_key, metric_label in metric_labels.items():
            rows.append(
                {
                    "classe": label,
                    "metrique": metric_label,
                    "valeur": PER_CLASS_METRICS[key][metric_key],
                }
            )
    return (
        alt.Chart(alt.Data(values=rows))
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("metrique:N", title=None),
            y=alt.Y("valeur:Q", title="Score (%)", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("classe:N", legend=alt.Legend(title="Classe")),
            xOffset=alt.XOffset("classe:N"),
            tooltip=[
                alt.Tooltip("classe:N", title="Classe"),
                alt.Tooltip("metrique:N", title="Métrique"),
                alt.Tooltip("valeur:Q", title="Score (%)", format=".1f"),
            ],
        )
        .properties(height=320)
    )


def build_overall_metrics_chart() -> alt.Chart:
    overall_rows = [{"metrique": key, "valeur": value} for key, value in HISTORICAL_OVERALL.items()]
    return (
        alt.Chart(alt.Data(values=overall_rows))
        .mark_bar(color=DESIGN["accent"], cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
        .encode(
            x=alt.X("metrique:N", title=None),
            y=alt.Y("valeur:Q", title="Score (%)"),
            tooltip=[
                alt.Tooltip("metrique:N", title="Métrique"),
                alt.Tooltip("valeur:Q", title="Score (%)", format=".1f"),
            ],
        )
        .properties(height=240)
    )


def persons_to_csv(persons) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(
        buffer,
        fieldnames=["identifiant", "casque", "gilet", "statut", "justification"],
        delimiter=";",
    )
    writer.writeheader()
    for index, person in enumerate(persons, start=1):
        writer.writerow(
            {
                "identifiant": f"P{index:02d}",
                "casque": person.helmet,
                "gilet": person.vest,
                "statut": person.status,
                "justification": person.reason,
            }
        )
    return buffer.getvalue()


def equipment_badge(state: str) -> str:
    if state == ASSOCIATED:
        return "🟢 " + state
    if state == MISSING_VISIBLE:
        return "🔴 " + state
    if state in {NOT_VISIBLE, AMBIGUOUS}:
        return "🟠 " + state
    return "⚪ " + state


def kpi_main_card(title: str, value: str, accent: str, icon_svg: str) -> str:
    return f"""
    <div class="pv-kpi-main" style="border-top: 3px solid {accent};">
      <div class="icon-row">
        <span class="title">{title}</span>
        <span>{icon_svg}</span>
      </div>
      <div class="value">{value}</div>
    </div>
    """


def kpi_compact(label: str, value: str) -> str:
    return f'<div class="pv-kpi-compact"><div class="label">{label}</div><div class="value">{value}</div></div>'


def legend_block() -> str:
    items = [
        (DESIGN["compliant"], "Conforme"),
        (DESIGN["suspected"], "Non-conformité suspectée"),
        (DESIGN["unknown"], "Indéterminé"),
        (DESIGN["helmet"], "Casque associé"),
        (DESIGN["vest"], "Gilet associé"),
        ("#9CA3AF", "Équipement non associé"),
    ]
    parts = "".join(
        f'<span class="pv-legend-item"><i class="pv-swatch" style="background:{c};"></i>{t}</span>'
        for c, t in items
    )
    return f'<div class="pv-legend">{parts}</div>'


def render_header(model_state: dict) -> None:
    ready = model_state["model"] is not None
    badge_class = "pv-badge pv-badge--ok" if ready else "pv-badge pv-badge--err"
    status_text = "Modèle prêt" if ready else "Modèle indisponible"
    st.markdown(
        f"""
        <div class="pv-app-header">
          <div class="pv-brand">
            {shield_icon_html()}
            <div>
              <h1>PPE Vision</h1>
              <p>AI-powered safety inspection</p>
            </div>
          </div>
          <div class="pv-badges">
            <span class="{badge_class}"><i class="pv-dot"></i>{status_text}</span>
            <span class="pv-badge pv-badge--accent">YOLOv8n</span>
            <span class="pv-badge">CPU</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if model_state["error"]:
        st.error(f"Chargement du modèle : {model_state['error']}")


def render_sidebar() -> tuple[float, DrawOptions, bool]:
    st.markdown("#### Paramètres de détection")
    confidence = st.slider(
        "Seuil de confiance",
        min_value=0.05,
        max_value=0.95,
        value=DEFAULT_CONFIDENCE,
        step=0.05,
        help="Score minimum YOLO pour conserver une détection.",
    )
    st.caption(f"Seuil actuel : **{confidence:.2f}** — plus il est élevé, moins il y a de détections.")

    st.markdown("---")
    st.markdown("#### Affichage")
    show_persons = st.checkbox("Afficher les personnes", value=True)
    show_helmets = st.checkbox("Afficher les casques", value=True)
    show_vests = st.checkbox("Afficher les gilets", value=True)
    show_scores = st.checkbox("Afficher les scores de confiance", value=True)
    show_zones = st.checkbox("Zones géométriques tête / torse", value=False)
    fullscreen = st.checkbox("Image annotée pleine largeur", value=False)

    opts = DrawOptions(
        show_persons=show_persons,
        show_helmets=show_helmets,
        show_vests=show_vests,
        show_scores=show_scores,
        show_zones=show_zones,
    )

    st.markdown("---")
    st.markdown("#### Informations techniques")
    st.markdown(
        f"""
        - **Modèle :** YOLOv8n (`best.pt`)
        - **Entrée :** {IMGSZ} × {IMGSZ}
        - **Device :** CPU
        - **Classes :** person, helmet, vest
        """
    )

    with st.expander("Règles de conformité", expanded=False):
        st.markdown(
            "- Casque **porté** si son centre est dans les **30 % supérieurs** de la personne.\n"
            "- Gilet **porté** si son centre est entre **30 % et 75 %** (marge horizontale 10 %).\n"
            "- Casque bas (ex. à la main) : **non** compté comme porté.\n"
            "- Attribution gloutonne ; ambiguïté si le second score ≥ **75 %** du premier.\n"
            "- L'absence de détection **ne prouve pas** l'absence d'équipement."
        )

    if st.session_state.get("cold_start_ms") is not None:
        st.markdown("---")
        st.markdown("#### Temps d'inférence")
        st.metric("Première inférence mesurée", f"{st.session_state.cold_start_ms:.0f} ms")
        if st.session_state.get("last_inference_ms") is not None:
            st.caption(f"Dernière inférence : {st.session_state.last_inference_ms:.0f} ms")

    return confidence, opts, fullscreen


def run_analysis(image: np.ndarray, confidence: float, signature: str, model_state: dict) -> None:
    if model_state["model"] is None:
        st.error("Impossible d'analyser : le modèle n'est pas chargé.")
        return
    with st.spinner("Analyse en cours sur CPU…"):
        try:
            result = infer_image(model_state["model"], image, confidence=confidence)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Erreur d'inférence : {exc}")
            return
    report = assess(result.detections, result.width, result.height)
    elapsed_ms = result.elapsed_s * 1000
    record_inference_timing(elapsed_ms)
    st.session_state.analysis = {
        "signature": signature,
        "confidence": confidence,
        "result": result,
        "report": report,
        "image_bgr": image,
        "elapsed_ms": elapsed_ms,
    }


def render_empty_state() -> None:
    st.markdown(
        """
        <div class="pv-empty">
          <div style="font-size:2rem;">📷</div>
          <h3>Aucune analyse en cours</h3>
          <p>Importez une photo de chantier ou choisissez une image de test, puis lancez l'analyse.</p>
          <div class="pv-steps">
            <div class="pv-step"><strong>Étape 1</strong><span>Importer une image JPG / PNG</span></div>
            <div class="pv-step"><strong>Étape 2</strong><span>Lancer l'analyse CPU</span></div>
            <div class="pv-step"><strong>Étape 3</strong><span>Consulter conformité et rapports</span></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_import_controls(
    confidence: float,
    model_state: dict,
) -> tuple[np.ndarray | None, str | None, bool]:
    st.markdown('<div class="pv-upload-zone">', unsafe_allow_html=True)
    st.markdown("##### Importer une image de chantier")
    st.caption("Formats acceptés : JPG, JPEG, PNG.")
    uploaded = st.file_uploader(
        "Fichier image",
        type=["jpg", "jpeg", "png"],
        key=f"uploader_{st.session_state.upload_key}",
        label_visibility="collapsed",
    )
    sample_name: str | None = None
    if SAMPLES:
        sample_name = st.selectbox(
            "Image du jeu de test (optionnel)",
            options=[None, *[path.name for path in SAMPLES]],
            format_func=lambda value: "—" if value is None else value,
        )

    image = None
    if uploaded is not None:
        try:
            image = read_upload(uploaded)
        except ValueError as error:
            st.error(str(error))
    elif sample_name:
        try:
            image = load_image(next(path for path in SAMPLES if path.name == sample_name))
        except (ValueError, StopIteration) as error:
            st.error(str(error))

    signature = source_signature(uploaded, sample_name)
    st.markdown("</div>", unsafe_allow_html=True)

    col_run, col_reset = st.columns([2, 1])
    analyze_clicked = col_run.button("Lancer l'analyse", type="primary", use_container_width=True)
    if col_reset.button("Réinitialiser", use_container_width=True):
        st.session_state.analysis = None
        st.session_state.upload_key += 1
        st.rerun()

    if analyze_clicked:
        if image is None:
            st.warning("Sélectionnez ou importez une image avant de lancer l'analyse.")
        else:
            run_analysis(image, confidence, signature or "", model_state)

    analysis = st.session_state.analysis
    params_stale = (
        analysis is not None
        and signature is not None
        and (analysis["signature"] != signature or abs(analysis["confidence"] - confidence) > 1e-9)
    )
    if params_stale:
        st.markdown(
            '<div class="pv-pending">Image ou seuil modifié depuis la dernière analyse. '
            "Cliquez sur <strong>Lancer l'analyse</strong> pour mettre à jour les résultats.</div>",
            unsafe_allow_html=True,
        )
    elif image is not None and analysis is None:
        st.info("Image prête. Cliquez sur **Lancer l'analyse** pour exécuter la détection.")

    return image, signature, params_stale


def render_analysis_results(draw_opts: DrawOptions, fullscreen: bool) -> None:
    bundle = st.session_state.analysis
    if bundle is None:
        render_empty_state()
        return

    result = bundle["result"]
    report = bundle["report"]
    image = bundle["image_bgr"]
    elapsed_ms = bundle["elapsed_ms"]
    confidence = bundle["confidence"]
    overlay = draw_compliance(image, result.detections, report, draw_opts)

    counts = report.counts
    class_counts = count_by_class(result.detections)
    n_persons = len(report.persons)

    st.markdown('<div class="pv-section-title">Indicateurs</div>', unsafe_allow_html=True)
    icons = {
        "persons": '<svg width="22" height="22" fill="none" stroke="#38BDF8" stroke-width="2"><circle cx="11" cy="7" r="3"/><path d="M4 19c0-4 3-6 7-6s7 2 7 6"/></svg>',
        "ok": '<svg width="22" height="22" fill="none" stroke="#4ADE80" stroke-width="2"><path d="M5 11l4 4 8-9"/></svg>',
        "bad": '<svg width="22" height="22" fill="none" stroke="#FB7185" stroke-width="2"><path d="M6 6l10 10M16 6L6 16"/></svg>',
        "unk": '<svg width="22" height="22" fill="none" stroke="#FBBF24" stroke-width="2"><circle cx="11" cy="11" r="8"/><path d="M11 7v5"/></svg>',
    }
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(kpi_main_card("Personnes détectées", str(n_persons), DESIGN["person"], icons["persons"]), unsafe_allow_html=True)
    k2.markdown(kpi_main_card("Conformes", str(counts[STATUS_COMPLIANT]), DESIGN["compliant"], icons["ok"]), unsafe_allow_html=True)
    k3.markdown(
        kpi_main_card("Non-conformités suspectées", str(counts[STATUS_SUSPECTED]), DESIGN["suspected"], icons["bad"]),
        unsafe_allow_html=True,
    )
    k4.markdown(
        kpi_main_card("Indéterminées", str(counts[STATUS_UNKNOWN]), DESIGN["unknown"], icons["unk"]),
        unsafe_allow_html=True,
    )

    s1, s2, s3, s4 = st.columns(4)
    s1.markdown(kpi_compact("Casques détectés", str(class_counts["helmet"])), unsafe_allow_html=True)
    s2.markdown(kpi_compact("Gilets détectés", str(class_counts["vest"])), unsafe_allow_html=True)
    s3.markdown(kpi_compact("Temps d'inférence", f"{elapsed_ms:.0f} ms"), unsafe_allow_html=True)
    s4.markdown(kpi_compact("Seuil utilisé", f"{confidence:.2f}"), unsafe_allow_html=True)

    if st.session_state.get("cold_start_ms") is not None:
        if st.session_state.inference_run_count > 1:
            st.caption(
                f"Première inférence mesurée (démarrage à froid) : **{st.session_state.cold_start_ms:.0f} ms** · "
                f"dernière analyse : **{elapsed_ms:.0f} ms**."
            )
        else:
            st.caption(f"Première inférence mesurée (démarrage à froid) : **{elapsed_ms:.0f} ms**.")

    st.markdown('<div class="pv-section-title">Visualisation des détections</div>', unsafe_allow_html=True)
    if fullscreen:
        st.image(bgr_to_rgb(overlay), caption="Image annotée", use_container_width=True)
    else:
        left, right = st.columns(2, gap="medium")
        with left:
            st.image(bgr_to_rgb(image), caption="Image originale", use_container_width=True)
        with right:
            st.image(bgr_to_rgb(overlay), caption="Image annotée", use_container_width=True)
    st.markdown(legend_block(), unsafe_allow_html=True)

    ok, encoded = cv2.imencode(".png", overlay)
    if ok:
        st.download_button(
            "Télécharger l'image annotée (PNG)",
            data=encoded.tobytes(),
            file_name="ppe_vision_annotated.png",
            mime="image/png",
        )

    st.markdown('<div class="pv-section-title">Analyse des résultats</div>', unsafe_allow_html=True)
    chart_a, chart_b = st.columns(2)
    with chart_a:
        donut = build_donut_chart(counts, n_persons)
        if donut is None:
            st.warning(
                "Aucune personne détectée — répartition des statuts indisponible. "
                "Cela ne signifie pas qu'il n'y a personne sur l'image."
            )
        else:
            st.altair_chart(donut, use_container_width=True)
    with chart_b:
        st.altair_chart(build_detection_bar_chart(class_counts), use_container_width=True)

    st.markdown("##### Tableau d'inspection")
    if not report.persons:
        st.warning("Aucune personne détectée.")
    else:
        status_filter = st.selectbox(
            "Filtrer par statut",
            options=["Tous", STATUS_COMPLIANT, STATUS_SUSPECTED, STATUS_UNKNOWN],
            format_func=lambda value: "Tous les statuts" if value == "Tous" else STATUS_LABELS.get(value, value),
        )
        rows = []
        for index, person in enumerate(report.persons, start=1):
            if status_filter != "Tous" and person.status != status_filter:
                continue
            rows.append(
                {
                    "Identifiant": f"P{index:02d}",
                    "Casque": equipment_badge(person.helmet),
                    "Gilet": equipment_badge(person.vest),
                    "Statut": person.status,
                    "Justification": person.reason,
                }
            )
        st.dataframe(rows, hide_index=True, width="stretch")
        st.download_button(
            "Exporter le tableau (CSV)",
            data=persons_to_csv(report.persons),
            file_name="ppe_vision_inspection.csv",
            mime="text/csv",
        )


def tab_performance() -> None:
    st.markdown("### Performances historiques du modèle")
    st.caption(
        f"Évaluation sur le split **test** ({TEST_IMAGES} images) — distincte de l'image analysée dans l'onglet Analyse."
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Precision", f"{HISTORICAL_OVERALL['Precision']:.1f} %")
    c2.metric("Recall", f"{HISTORICAL_OVERALL['Recall']:.1f} %")
    c3.metric("mAP@50", f"{HISTORICAL_OVERALL['mAP@50']:.1f} %")
    c4.metric("mAP@50–95", f"{HISTORICAL_OVERALL['mAP@50–95']:.1f} %")

    st.altair_chart(build_overall_metrics_chart(), use_container_width=True)

    st.markdown("#### Performances par classe (test)")
    st.dataframe(
        [
            {
                "Classe": name,
                "Precision (%)": PER_CLASS_METRICS[name]["Precision"],
                "Recall (%)": PER_CLASS_METRICS[name]["Recall"],
                "mAP@50 (%)": PER_CLASS_METRICS[name]["mAP@50"],
                "mAP@50–95 (%)": PER_CLASS_METRICS[name]["mAP@50–95"],
            }
            for name in ("person", "helmet", "vest")
        ],
        hide_index=True,
        width="stretch",
    )
    st.altair_chart(build_class_comparison_chart(), use_container_width=True)

    st.markdown("#### Configuration d'entraînement")
    st.markdown(
        f"""
        | Élément | Valeur |
        | --- | --- |
        | Dataset | {TRAINING_CONFIG['dataset']} |
        | Images | {TRAINING_CONFIG['images']:,} |
        | Annotations (cibles) | {TRAINING_CONFIG['annotations']:,} |
        | Epochs | {TRAINING_CONFIG['epochs']} |
        | Batch size | {TRAINING_CONFIG['batch']} |
        | Optimiseur | {TRAINING_CONFIG['optimizer']} |
        | Meilleure epoch | {TRAINING_CONFIG['best_epoch']} |
        """
    )
    st.caption("Sources : README.md, RAPPORT_PROJET.md et exports Ultralytics du projet.")


def tab_about() -> None:
    st.markdown("### Objectif")
    st.write(
        "PPE Vision détecte personnes, casques et gilets sur des photos de chantier, puis estime un statut "
        "de conformité par association géométrique des boîtes — sans second modèle."
    )
    st.markdown("### Pipeline de traitement")
    st.markdown(
        """
        <div class="pv-pipeline">
          <span>Image d'entrée</span><span class="arrow">→</span>
          <span>Prétraitement (letterbox 416)</span><span class="arrow">→</span>
          <span>YOLOv8n</span><span class="arrow">→</span>
          <span>Détection multi-classes</span><span class="arrow">→</span>
          <span>Association géométrique</span><span class="arrow">→</span>
          <span>Rapport de conformité</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("### Technologies")
    st.markdown("Python · PyTorch · Ultralytics · OpenCV · Streamlit")
    st.markdown("### Limites scientifiques et techniques")
    st.markdown(
        "- Le modèle ne prédit pas directement l'absence d'équipement (`no-helmet` / `no-vest` retirées des labels).\n"
        "- La conformité repose sur la géométrie des boîtes : elle ne prouve ni le port réel ni l'absence d'un EPI.\n"
        "- Le mAP@50–95 de **test** (50,1 %) est inférieur au meilleur score de **validation** (epoch 18).\n"
        "- La classe `vest` présente le rappel le plus faible sur le test.\n"
        "- Inférence CPU : la première requête peut être nettement plus lente (initialisation)."
    )


def main() -> None:
    init_session_state()
    st.set_page_config(
        page_title="PPE Vision",
        page_icon="🦺",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_css()
    model_state = model_resource()
    render_header(model_state)

    st.markdown(
        '<div class="pv-disclaimer"><strong>Avertissement :</strong> l\'absence de détection ne prouve pas '
        "l'absence de l'équipement. Un statut suspecté n'est pas une preuve de non-port.</div>",
        unsafe_allow_html=True,
    )

    with st.sidebar:
        confidence, draw_opts, fullscreen = render_sidebar()

    tab_analysis, tab_perf, tab_about_view = st.tabs(["Analyse", "Performances du modèle", "À propos"])

    with tab_analysis:
        render_import_controls(confidence, model_state)
        render_analysis_results(draw_opts, fullscreen)

    with tab_perf:
        tab_performance()

    with tab_about_view:
        tab_about()


if __name__ == "__main__":
    main()