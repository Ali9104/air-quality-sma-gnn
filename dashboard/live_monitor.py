
import json
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import plotly.express as px
import streamlit as st


RUNTIME_FILE = (
    Path(__file__).resolve().parent
    / "runtime"
    / "latest_predictions.json"
)


@st.fragment(run_every="2s")
def render_live_monitor():

    st.subheader("Simulation SMA en direct")

    st.caption(
        "Résultats transmis par JADE après chaque appel "
        "au modèle GNN via FastAPI."
    )

    if not RUNTIME_FILE.exists():
        st.info("En attente du démarrage de JADE.")
        return

    try:
        snapshot = json.loads(
            RUNTIME_FILE.read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        st.warning("Lecture temporairement indisponible.")
        return

    if snapshot.get("status") != "running":
        st.info("En attente de la première prédiction.")
        return

    required = {
        "session_id", "cycle", "config", "model",
        "timestamp", "prediction_timestamp",
        "updated_at", "latency_ms", "stations",
        "station_count",
    }

    if not required.issubset(snapshot):
        st.warning("Résultats SMA incomplets.")
        return

    try:
        updated_at = datetime.fromisoformat(
            snapshot["updated_at"].replace("Z", "+00:00")
        )

        age = (
            datetime.now(timezone.utc) - updated_at
        ).total_seconds()

        frame = pd.DataFrame(snapshot["stations"])

        columns = [
            "station", "pm25", "pm10",
            "temperature", "humidity", "pm25_next_hour",
        ]

        if (
            not set(columns).issubset(frame.columns)
            or len(frame) != snapshot["station_count"]
            or frame.empty
        ):
            st.warning("Données des stations incomplètes.")
            return

    except (ValueError, TypeError, KeyError):
        st.warning("Format des résultats invalide.")
        return

    if age <= 15:
        st.success("Simulation active — résultats récents")
    else:
        st.warning(
            "Aucune mise à jour récente. "
            "JADE est peut-être arrêté ou en attente."
        )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Cycle", snapshot["cycle"])
    c2.metric("Stations", snapshot["station_count"])
    c3.metric("Modèle", snapshot["model"])
    c4.metric(
        "Latence HTTP",
        f"{snapshot['latency_ms']:.2f} ms"
    )

    st.caption(
        f"Configuration : {snapshot['config']} | "
        f"Date simulée : {snapshot['timestamp']} | "
        f"Date cible : {snapshot['prediction_timestamp']}"
    )

    c5, c6 = st.columns(2)

    c5.metric(
        "PM2.5 moyen actuel",
        f"{frame['pm25'].mean():.2f} µg/m³"
    )

    c6.metric(
        "PM2.5 moyen prédit à t+1h",
        f"{frame['pm25_next_hour'].mean():.2f} µg/m³"
    )

    comparison = frame[
        ["station", "pm25", "pm25_next_hour"]
    ].rename(columns={
        "station": "Station",
        "pm25": "Mesure actuelle",
        "pm25_next_hour": "Prévision à t+1h",
    })

    figure = px.bar(
        comparison,
        x="Station",
        y=["Mesure actuelle", "Prévision à t+1h"],
        barmode="group",
        title="PM2.5 par station — dernier cycle",
        labels={
            "value": "PM2.5 (µg/m³)",
            "variable": "Série",
        },
        color_discrete_sequence=["#14b8a6", "#a78bfa"],
    )

    st.plotly_chart(
        figure,
        key="live-comparison",
        width="stretch",
    )

    st.subheader("Mesures et prédictions des agents")

    st.dataframe(
        frame[columns].rename(columns={
            "station": "Station",
            "pm25": "PM2.5 actuel (µg/m³)",
            "pm10": "PM10 (µg/m³)",
            "temperature": "Température (°C)",
            "humidity": "Humidité (%)",
            "pm25_next_hour": "PM2.5 prédit (µg/m³)",
        }),
        hide_index=True,
        width="stretch",
    )

    st.caption(
        "Rejeu accéléré de données historiques. "
        "Actualisation automatique toutes les 2 secondes. "
        "Les prévisions concernent l'heure suivante, "
        "et non la pollution actuelle de Pékin."
    )
