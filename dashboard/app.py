"""Dashboard Streamlit pour les observations et les résultats du GNN."""
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gnn.config import DATA, MODELS, RESULTS, stations_for
from live_monitor import render_live_monitor

LABELS = {
    "persistence": "Persistance",
    "mlp": "MLP individuel",
    "gcn": "GCN simple",
    "gcn_skip": "GCN + skip",
}

st.set_page_config(page_title="Air Beijing", page_icon="🌐", layout="wide")


@st.cache_data
def observations():
    return pd.read_csv(
        DATA / "air_quality_clean.csv",
        usecols=["timestamp", "station", "PM2.5", "PM10"],
        parse_dates=["timestamp"],
    )


@st.cache_data
def graph_data(stations):
    metadata = json.loads((DATA / "stations.json").read_text(encoding="utf-8"))
    nodes = pd.DataFrame(metadata["stations"]).set_index("name").loc[stations]
    adjacency = pd.read_csv(DATA / "adjacency_matrix.csv", index_col=0)
    edges = [
        (a, b) for i, a in enumerate(stations)
        for b in stations[i + 1:] if adjacency.loc[a, b]
    ]
    return nodes, edges


@st.cache_data
def prediction_data(config, kind):
    from gnn.data import load_split
    from gnn.inference import load_model
    from gnn.train import predict

    model, metadata = load_model(MODELS / f"{kind}_{config}.pt")
    stations = list(metadata["stations"])
    split = load_split("test", stations)
    predicted = predict(model, split)
    index = pd.MultiIndex.from_product(
        [pd.to_datetime(split.times) + pd.Timedelta(hours=1), stations],
        names=["timestamp", "station"],
    )
    result = pd.DataFrame(
        {"Mesure": split.y.numpy().ravel(), "Prévision": predicted.ravel()},
        index=index,
    )
    return result.loc[split.mask.numpy().ravel()].reset_index()


def scoped(frame, stations, start, end):
    return frame.loc[
        frame["station"].isin(stations)
        & frame["timestamp"].ge(pd.Timestamp(start))
        & frame["timestamp"].lt(pd.Timestamp(end) + pd.Timedelta(days=1))
    ]


def network_figure(nodes, edges, selected):
    x, y = [], []
    for a, b in edges:
        x.extend([nodes.at[a, "longitude"], nodes.at[b, "longitude"], None])
        y.extend([nodes.at[a, "latitude"], nodes.at[b, "latitude"], None])
    figure = go.Figure(go.Scatter(
        x=x, y=y, mode="lines", hoverinfo="skip", line={"color": "#64748b", "width": 2},
    ))
    figure.add_trace(go.Scatter(
        x=nodes["longitude"], y=nodes["latitude"], text=nodes.index,
        mode="markers+text", textposition="top center",
        marker={"size": 12, "color": ["#14b8a6" if n in selected else "#94a3b8" for n in nodes.index]},
        hovertemplate="%{text}<br>Longitude %{x}<br>Latitude %{y}<extra></extra>",
    ))
    figure.update_layout(
        showlegend=False, xaxis_title="Longitude (°E)", yaxis_title="Latitude (°N)",
        margin={"l": 20, "r": 30, "t": 30, "b": 25}, height=460,
    )
    return figure


def main():
    data = observations()
    st.sidebar.header("Filtres")
    config = st.sidebar.selectbox("Configuration", ["3st", "12st"],
                                  format_func=lambda value: f"{value.removesuffix('st')} stations", key="configuration")
    stations = stations_for(config)
    selected = st.sidebar.multiselect("Stations", stations, default=stations, key=f"stations-{config}")
    first, last = data["timestamp"].min().date(), data["timestamp"].max().date()
    period = st.sidebar.date_input("Période", (last - pd.Timedelta(days=27), last),
                                   min_value=first, max_value=last)
    resolution = st.sidebar.selectbox("Résolution des courbes", ["Journalière", "Horaire"])
    freq = "D" if resolution == "Journalière" else "h"

    st.title("Qualité de l’air à Pékin")
    st.caption("Mesures historiques • Réseau de stations • Prévisions de PM2.5 à une heure")
    if len(period) != 2:
        st.info("Sélectionnez une date de début et une date de fin.")
        return
    if not selected:
        st.info("Sélectionnez au moins une station.")
        return
    start, end = period
    filtered = scoped(data, selected, start, end)
    measures = st.columns(4)
    for column, (label, value) in zip(measures, [
        ("Stations sélectionnées", str(len(selected))),
        ("PM2.5 moyen", concentration(filtered["PM2.5"].mean())),
        ("PM10 moyen", concentration(filtered["PM10"].mean())),
        ("Lignes horaires", f"{len(filtered):,}".replace(",", " ")),
    ]):
        column.metric(label, value)

    pollution, network, forecast, metrics, live = st.tabs(
    [
        "Pollution",
        "Réseau collaboratif",
        "Prévisions GNN",
        "Métriques",
        "Simulation SMA en direct",
    ]
    )
    with pollution:
        pollutant = st.radio("Polluant", ["PM2.5", "PM10"], horizontal=True)
        st.caption("Série prétraitée du projet, avec imputations lorsqu’une donnée manque.")
        curve = filtered.groupby(
            ["station", pd.Grouper(key="timestamp", freq=freq)], as_index=False
        )[pollutant].mean()
        figure = px.line(
            curve, x="timestamp", y=pollutant, color="station",
            labels={"timestamp": "Date", pollutant: f"{pollutant} (µg/m³)", "station": "Station"},
        )
        st.plotly_chart(figure, key="pollution-chart")
    with network:
        nodes, edges = graph_data(stations)
        st.subheader(f"{len(nodes)} stations · {len(edges)} liaisons")
        st.caption("Graphe de la configuration active. Les stations filtrées sont en vert.")
        st.plotly_chart(network_figure(nodes, edges, selected), key="network-chart")
    with forecast:
        kind = st.selectbox("Modèle GNN", ["gcn_skip", "gcn"], format_func=LABELS.get, key="model")
        station = st.selectbox("Station à comparer", selected)
        st.caption("Inférence des poids fournis sur le jeu de test. Seules les cibles valides "
                   "sont affichées à l’heure prédite (t+1).")
        preds = scoped(prediction_data(config, kind), [station], start, end)
        if preds.empty:
            st.info("Aucune cible valide du jeu de test pour cette station et cette période.")
        else:
            curve = preds.resample(freq, on="timestamp")[["Mesure", "Prévision"]].mean().reset_index()
            figure = px.line(
                curve, x="timestamp", y=["Mesure", "Prévision"],
                labels={"timestamp": "Date cible", "value": "PM2.5 (µg/m³)", "variable": "Série"},
                color_discrete_sequence=["#14b8a6", "#a78bfa"],
            )
            st.plotly_chart(figure, key="prediction-chart")
    with metrics:
        report = json.loads((RESULTS / f"metrics_{config}.json").read_text(encoding="utf-8"))
        st.subheader("Évaluation sur le jeu de test")
        start_test, end_test = (pd.Timestamp(value).date() for value in report["period"])
        st.caption(f"{report['test_points']:,} points valides du {start_test:%d/%m/%Y} au "
                   f"{end_test:%d/%m/%Y}. Résultats globaux de la configuration, "
                   "issus du rapport d’évaluation des poids déployés.")
        rows = [
            {"Modèle": LABELS[kind], **report["models"][kind]["deployed"]}
            for kind in LABELS
        ]
        st.dataframe(
            pd.DataFrame(rows), hide_index=True, width="stretch",
            column_config={
                "MAE": st.column_config.NumberColumn("MAE (µg/m³)", format="%.2f"),
                "RMSE": st.column_config.NumberColumn("RMSE (µg/m³)", format="%.2f"),
                "R2": st.column_config.NumberColumn("R²", format="%.3f"),
            },
        )
    with live:
        render_live_monitor()


def concentration(value):
    return f"{value:.1f} µg/m³" if pd.notna(value) else "—"


if __name__ == "__main__":
    main()
