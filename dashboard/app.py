"""Tableau de bord du système multi-agent (Streamlit).

    streamlit run dashboard/app.py

Quatre onglets :
  - Temps réel : rejeu des données de test comme un flux (simulation), prévisions des agents ;
  - Messages des agents : renifleur des messages ACL échangés, avec filtres ;
  - Agents : état, entrées, décisions et raisons de chaque agent ;
  - Modèles : métriques des modèles entraînés.
"""
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import outils as o

st.set_page_config(page_title="Qualité de l'air : système multi-agent", layout="wide")

META = o.meta()
CLASSES = META["classes"]
SEUILS = META["seuils"]
STATIONS = META["stations"]
PASTILLES = ["🟢", "🟡", "🟠", "🔴", "🟣", "🟤"]   # couleurs officielles HJ 633-2012
NOMS_MODELES = {
    "persistance": "Persistance", "gradient_boosting": "Gradient boosting",
    "lstm": "LSTM", "federe": "LSTM fédéré (FedAvg)", "gnn": "GNN",
    "gnn_ameliore": "GNN amélioré", "gnn_final": "GNN (final)",
    "gradient_boosting_final": "Gradient boosting (final)",
    "ensemble": "Ensemble GNN + GB", "final": "Final (ensemble réentraîné)",
}
DECISIONS = {
    "remplacement-valeur": "Valeur remplacée", "valeur-ecartee": "Valeur écartée",
    "demande-aide": "Demande d'aide", "vote-pondere": "Vote pondéré",
    "reputation": "Réputations mises à jour", "alerte": "Alerte station",
    "repli-persistance": "Repli sur la persistance", "changement-modele": "Changement de modèle",
    "alerte-ville-debut": "Début d'alerte ville", "alerte-ville-fin": "Fin d'alerte ville",
}
# Couleurs des séries (palette catégorielle validée, ordre fixe) et de l'état « défaillant ».
BLEU, ORANGE, AQUA, ROUGE = "#257de0", "#f47230", "#00b894", "#dc3c3d"
GRILLE, AXE, ENCRE2 = "#e7e7e7", "#c2c2c2", "#666666"
FUSEAU = datetime.now().astimezone().tzinfo


def libelle(c):
    if c is None or (isinstance(c, float) and np.isnan(c)):
        return "—"
    return f"{PASTILLES[int(c)]} {CLASSES[int(c)]}"


def classe(pm25):
    """Même règle que les agents : nombre de seuils strictement dépassés."""
    return np.searchsorted(SEUILS, pm25, side="left")


def resume_lancement(info):
    donnees = {v: k for k, v in o.FLUX.items()}.get(info["flux"], info["flux"])
    modele = (nom_modele(info["modele"]) + " (fixe)" if info["modele_fixe"]
              else "automatique (Coordinateur)")
    return (f"mode {info['mode']} · {donnees.lower()} · modèle {modele} · "
            f"1 h simulée = {info['vitesse_ms'] / 1000:g} s · lancé le "
            f"{info['debut'].replace('T', ' à ')}")


def microgrammes(v, vide="—"):
    return vide if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.0f} µg/m³"


def nom_modele(m):
    return NOMS_MODELES.get(m, m)


@st.cache_data(show_spinner=False)
def verite():
    return o.verite()


@st.cache_data(show_spinner=False)
def flux(nom):
    return o.charger_flux(nom)


@st.cache_data(show_spinner=False, max_entries=2000)
def central(api, nom_flux, heure, modele):
    return o.prevision_centrale(api, flux(nom_flux), heure, modele)


def tuile(col, titre, valeur, note=""):
    col.markdown(f"<div style='font-size:0.85rem;color:{ENCRE2}'>{titre}</div>"
                 f"<div style='font-size:1.35rem;font-weight:600;line-height:1.4'>{valeur}</div>"
                 f"<div style='font-size:0.85rem;color:{ENCRE2}'>{note}</div>",
                 unsafe_allow_html=True)


def hauteur_table(n):
    return 35 * (n + 1) + 3


def mise_en_page(fig, hauteur=300):
    fig.update_layout(
        height=hauteur, margin=dict(l=10, r=130, t=30, b=10), plot_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, title=None),
        hovermode="x unified", font=dict(size=13))
    fig.update_xaxes(showgrid=False, linecolor=AXE, tickformat="%d/%m %Hh",
                     hoverformat="%d/%m/%Y %H:00")
    fig.update_yaxes(gridcolor=GRILLE, zeroline=False, linecolor=AXE)
    return fig


# ====================================================================== barre latérale

with st.sidebar:
    st.header("Simulation")
    api = st.text_input("Service de modèles (API)",
                        os.environ.get("API_URL", "http://127.0.0.1:8000"), key="api")
    api_ok, sante = o.etat_api(api)
    if api_ok:
        st.success(f"API connectée. Modèle par défaut : {nom_modele(sante['defaut'])}")
    elif sante is not None:
        st.error("Une ancienne version de l'API répond à cette adresse. "
                 "Arrêtez-la, puis lancez scripts/start_api.bat.")
    else:
        st.error("API injoignable. Lancez scripts/start_api.bat (ou .sh).")

    info, actif = o.lancement()
    if actif:
        # Rejeu en cours : on affiche ses options réelles, pas des widgets désactivés.
        st.markdown("**Rejeu en cours**")
        st.markdown(resume_lancement(info))
        if st.button("Arrêter le rejeu", width="stretch"):
            o.arreter(info["pid"])
            st.rerun()
    else:
        mode = st.radio("Mode des agents", ["collaboratif", "seul"],
                        format_func=lambda m: {"collaboratif": "Collaboratif (entraide, vote)",
                                               "seul": "Seul (chaque station isolée)"}[m])
        flux_choisi = st.selectbox("Données rejouées", list(o.FLUX))
        choix_modele = st.selectbox(
            "Modèle des stations", ["auto"] + o.MODELES_AGENTS,
            format_func=lambda m: "Automatique (choisi par le Coordinateur)" if m == "auto"
            else nom_modele(m) + " (fixe)",
            help="Les stations prévoient avec un modèle individuel. En mode automatique, le "
                 "Coordinateur garde le modèle qui a eu le plus de bonnes classes sur 72 h.")
        vitesse = st.select_slider("Vitesse", [250, 500, 1000, 2000], value=1000,
                                   format_func=lambda v: f"1 h simulée = {v / 1000:g} s")
        if st.button("Démarrer le rejeu", type="primary", disabled=not api_ok, width="stretch"):
            try:
                o.demarrer(mode, o.FLUX[flux_choisi],
                           "gradient_boosting" if choix_modele == "auto" else choix_modele,
                           choix_modele != "auto", vitesse, api)
                st.session_state.pop("centrales", None)
            except RuntimeError as e:
                st.error(str(e))
            st.rerun()
        if info:
            st.caption("Dernier rejeu : " + resume_lancement(info))
    auto = st.toggle("Actualisation automatique (2 s)", value=True)

RAFRAICHIR = 2 if auto else None

# ====================================================================== en-tête

st.title("Prédiction collaborative de la qualité de l'air")
st.info("**Simulation** : les données de test (juillet 2016 à février 2017, 12 stations de "
        "Pékin) sont rejouées heure par heure comme un flux. Il n'y a pas de capteurs réels. "
        "Chaque station prévoit la classe de PM2.5 (norme chinoise HJ 633-2012) dans 6 heures.",
        icon="🔁")

onglets = st.tabs(["Temps réel", "Messages des agents", "Agents", "Modèles"])


def lire_etat():
    """État écrit par les agents, ou None avec un message adapté."""
    etat = o.lire_json(o.LIVE / "etat.json")
    if etat and etat.get("heure"):
        return etat
    info_, actif_ = o.lancement()
    if actif_:
        st.info("Démarrage des agents (compilation Maven, création de la plateforme JADE)… "
                "Les premières prévisions arrivent après 24 heures simulées d'historique.")
    elif info_:
        st.warning("Le rejeu s'est arrêté avant d'écrire un état. Fin du journal JADE :")
        st.code(o.fin_journal_jade() or "(vide)")
    else:
        st.info("Aucune simulation en cours. Choisissez les options dans la barre latérale "
                "puis cliquez sur **Démarrer**.")
    return None


# ====================================================================== onglet Temps réel

@st.fragment(run_every=RAFRAICHIR)
def temps_reel():
    etat = lire_etat()
    if etat is None:
        return
    info_, actif_ = o.lancement()
    nom_flux = info_["flux"] if info_ else "flux_test.csv"
    heure = pd.Timestamp(etat["heure"])
    agents = etat["agents"]
    coord = agents.get("Coordinateur", {})
    heures_flux = flux(nom_flux).timestamp.drop_duplicates().sort_values()
    position = int((heures_flux <= heure).sum())

    c = st.columns(4)
    tuile(c[0], "Heure simulée", heure.strftime("%d/%m/%Y %H:00"))
    tuile(c[1], "Avancement du rejeu", f"{position} / {len(heures_flux)} h",
          "en cours" if actif_ else "arrêté")
    tuile(c[2], "Modèle des stations", nom_modele(coord.get("modele", "?")),
          "fixé par l'utilisateur" if coord.get("modele_fixe") else "choisi par le Coordinateur")
    en_alerte = coord.get("stations_en_alerte", [])
    tuile(c[3], "Alerte ville", "🚨 oui" if coord.get("alerte_ville") else "non",
          f"{len(en_alerte)} station(s) prévoient une forte pollution" if en_alerte else "")

    # --- comparaison avec un modèle central (tous les modèles entraînés)
    modeles = (sante or {}).get("modeles", [])
    compare = st.selectbox(
        "Comparer avec un modèle central", ["aucun"] + modeles,
        format_func=lambda m: "Aucune comparaison" if m == "aucun" else nom_modele(m),
        help="Un modèle central voit les 12 stations à la fois (GNN, ensemble « final »…). "
             "Il reçoit le même flux que les agents, pannes comprises.", key="compare")
    pred_centrale = None
    if compare != "aucun" and api_ok:
        try:
            pred_centrale = central(api, nom_flux, str(heure), compare)["stations"]
            hist = st.session_state.setdefault("centrales", {}).setdefault(compare, {})
            hist[heure] = {s: v["classe"] for s, v in pred_centrale.items()}
        except Exception as e:     # noqa: BLE001 (affiché tel quel à l'utilisateur)
            st.warning(f"Prévision centrale indisponible : {e}")

    # --- tableau des 12 stations
    lignes = []
    for s in STATIONS:
        a = agents.get(s, {})
        p = a.get("derniere_prevision") or {}
        panne = a.get("capteur") == "defaillant"
        ligne = {
            "Station": s,
            "PM2.5 mesuré": microgrammes(a.get("pm25_brut"), "aucune valeur"),
            "Capteur": "⚠️ défaillant" if panne else "✅ fiable",
            "Diagnostic": a.get("raison_capteur", "") if panne else "",
            "PM2.5 retenu": microgrammes(p.get("pm25_retenu")),
            "Classe prévue à +6 h": libelle(p.get("classe")),
            "Confiance": "—" if p.get("confiance") is None else f"{p['confiance']:.0%}",
            "Aide des voisines": (f"oui ({len(p.get('votants', [])) - 1} voisines)"
                                  if p.get("aide") else "non"),
            "Alerte": "🚨" if p.get("alerte") else "",
        }
        if pred_centrale:
            pc = pred_centrale.get(s, {})
            ligne[f"Modèle central : {nom_modele(compare)}"] = libelle(pc.get("classe"))
        lignes.append(ligne)
    st.dataframe(
        pd.DataFrame(lignes), hide_index=True, width="stretch", height=hauteur_table(len(lignes)),
        column_config={
            "PM2.5 mesuré": st.column_config.TextColumn(help="Valeur envoyée par le capteur"),
            "Diagnostic": st.column_config.TextColumn(width="medium",
                                                      help="Règle qui a déclenché le diagnostic"),
            "PM2.5 retenu": st.column_config.TextColumn(
                help="Valeur utilisée par l'agent après contrôle du capteur "
                     "(remplacée par la moyenne des voisines si le capteur est défaillant)"),
            "Confiance": st.column_config.TextColumn(
                help="Probabilité de la classe prévue ; sous le seuil, la station demande de l'aide"),
        })

    # --- détail d'une station
    s = st.selectbox("Station détaillée", STATIONS, key="station_tr")
    prev = pd.DataFrame(o.lire_fin(o.LIVE / "previsions.jsonl", 12 * 80))
    if prev.empty or s not in set(prev.station):
        st.caption("Pas encore de prévision pour cette station.")
        return
    d = prev[prev.station == s].copy()
    d["heure"] = pd.to_datetime(d.heure)
    d = d[d.heure > heure - pd.Timedelta(hours=72)]

    g, dr = st.columns(2)
    # PM2.5 retenu (72 dernières heures) et heures où le capteur a été jugé défaillant
    g.markdown(f"**{s} : PM2.5 sur les 72 dernières heures (µg/m³)**")
    fig = go.Figure()
    fig.add_scatter(x=d.heure, y=d.pm25_retenu, name="Valeur retenue par l'agent",
                    line=dict(color=BLEU, width=2), hovertemplate="%{y:.0f} µg/m³")
    pannes = d[d.capteur == "defaillant"]
    if len(pannes):
        fig.add_scatter(x=pannes.heure, y=pannes.pm25_retenu, mode="markers",
                        name="Capteur jugé défaillant (valeur remplacée)",
                        marker=dict(symbol="x", size=9, color=ROUGE),
                        customdata=pannes.raison_capteur,
                        hovertemplate="%{customdata}<extra></extra>")
        rejetees = pannes[pannes.pm25_brut.notna()]
        if len(rejetees):
            fig.add_scatter(x=rejetees.heure, y=rejetees.pm25_brut, mode="markers",
                            name="Mesure rejetée du capteur",
                            marker=dict(size=8, color=ORANGE, line=dict(color="white", width=2)),
                            hovertemplate="mesure rejetée : %{y:.0f} µg/m³<extra></extra>")
    haut = np.nanmax(pd.concat([d.pm25_brut, d.pm25_retenu]).astype(float).to_numpy())
    for i, seuil in enumerate(SEUILS):
        if seuil <= haut * 1.15:
            fig.add_hline(y=seuil, line=dict(color=AXE, width=1, dash="dot"))
            fig.add_annotation(x=1, xref="paper", xanchor="left", y=seuil, yanchor="bottom",
                               text=f" {CLASSES[i + 1]}", showarrow=False,
                               font=dict(color=ENCRE2, size=11))
    g.plotly_chart(mise_en_page(fig), width="stretch")

    # Classe prévue (placée à l'heure visée, +6 h) contre classe observée
    dr.markdown("**Classe prévue 6 h à l'avance contre classe observée**")
    vraie = verite()[s]
    vraie = vraie[(vraie.index > heure - pd.Timedelta(hours=72)) & (vraie.index <= heure)]
    fig = go.Figure()
    fig.add_scatter(x=vraie.index, y=classe(vraie.to_numpy()), name="Classe observée",
                    line=dict(color=BLEU, width=6, shape="hv"), opacity=0.45)
    cible = d.heure + pd.Timedelta(hours=6)
    fig.add_scatter(x=cible, y=d.classe, name="Classe prévue par l'agent (6 h avant)",
                    line=dict(color=ORANGE, width=2, shape="hv"),
                    customdata=np.c_[d.heure.dt.strftime("%d/%m %H:00"), d.confiance],
                    hovertemplate="prévue le %{customdata[0]}, confiance %{customdata[1]:.0%}")
    hist_c = st.session_state.get("centrales", {}).get(compare, {})
    if compare != "aucun" and hist_c:
        hc = pd.Series({h: v.get(s) for h, v in hist_c.items()}).sort_index()
        hc = hc[hc.index > heure - pd.Timedelta(hours=72)]
        fig.add_scatter(x=hc.index + pd.Timedelta(hours=6), y=hc.values, mode="lines+markers",
                        name=f"Prévu par {nom_modele(compare)}",
                        line=dict(color=AQUA, width=2, shape="hv"), marker=dict(size=8))
    fig.add_vline(x=heure, line=dict(color=ENCRE2, width=1, dash="dash"))
    fig.add_annotation(x=heure, y=5.4, text="maintenant", showarrow=False, xanchor="right",
                       font=dict(color=ENCRE2, size=11))
    fig.update_yaxes(tickvals=list(range(6)), ticktext=CLASSES, range=[-0.5, 5.6])
    dr.plotly_chart(mise_en_page(fig), width="stretch")

    # Exactitude récente de cette station (prévisions dont l'heure visée est passée)
    connues = d[cible <= heure]
    if len(connues):
        obs = verite()[s].reindex(connues.heure + pd.Timedelta(hours=6)).to_numpy()
        ok = ~np.isnan(obs)
        if ok.any():
            justes = (classe(obs[ok]) == connues.classe.to_numpy()[ok]).mean()
            st.caption(f"{s}, prévisions des 72 dernières heures déjà vérifiables "
                       f"({ok.sum()}) : {justes:.0%} de classes justes.")


with onglets[0]:
    temps_reel()


# ====================================================================== onglet Messages

TYPES_ACL = ["INFORM", "REQUEST", "CFP", "PROPOSE", "REFUSE", "ACCEPT-PROPOSAL", "FAILURE"]
# Palette catégorielle validée, dans son ordre fixe ; le type est aussi écrit sur chaque flèche.
COULEURS_ACL = dict(zip(TYPES_ACL, ["#257de0", "#f47230", "#00b894", "#f2a600",
                                    "#ee7fac", "#008a17", "#6a4ce2"]))
ACTEURS = ["Horloge", "ServiceModeles", "Coordinateur"] + STATIONS


def coupe(texte, largeur=90, lignes=6):
    morceaux = [texte[i:i + largeur] for i in range(0, len(texte), largeur)][:lignes]
    return "<br>".join(morceaux) + ("…" if len(texte) > largeur * lignes else "")


def diagramme_sequence(m):
    """Diagramme de séquence façon renifleur JADE : une ligne de vie par agent, une flèche
    par message (de l'émetteur vers chaque récepteur), le temps descend."""
    presents = set(m.emetteur) | {r for x in m.recepteur for r in x.split(",")}
    acteurs = ACTEURS + sorted(presents - set(ACTEURS))
    pos = {a: i for i, a in enumerate(acteurs)}
    n = len(m)
    fig = go.Figure()
    for i in range(len(acteurs)):
        fig.add_shape(type="line", x0=i, x1=i, y0=-0.6, y1=n - 0.4, layer="below",
                      line=dict(color=AXE, width=1))
    # Une trace par type : segments séparés par None, pointe de flèche orientée sur le segment.
    traces = {}
    etiquettes = {"x": [], "y": [], "texte": []}
    survol = {"x": [], "y": [], "texte": []}
    for ligne, msg in enumerate(m.itertuples()):
        x0 = pos[msg.emetteur]
        dests = [pos[d] for d in msg.recepteur.split(",") if d in pos]
        t = traces.setdefault(msg.type, {"x": [], "y": [], "symbole": [], "taille": []})
        for x1 in dests:
            t["x"] += [x0, x1, None]
            t["y"] += [ligne, ligne, None]
            t["symbole"] += ["circle", "arrow", "circle"]
            t["taille"] += [0, 11, 0]
        if not dests:
            continue
        proche = min(dests, key=lambda x: abs(x - x0))
        loin = max(dests, key=lambda x: abs(x - x0))
        etiquettes["x"].append((x0 + proche) / 2)
        etiquettes["y"].append(ligne - 0.32)
        etiquettes["texte"].append(msg.type + (f" ×{len(dests)}" if len(dests) > 1 else ""))
        recepteur = msg.recepteur if len(dests) < 5 else f"{len(dests)} agents"
        info = (f"<b>{msg.type}</b> · {msg.ontologie}<br>{msg.emetteur} → {recepteur}"
                f"<br>heure simulée {msg.heure[:16]}<br>{coupe(msg.contenu)}")
        pas = np.linspace(min(x0, loin), max(x0, loin), 6)
        survol["x"] += list(pas)
        survol["y"] += [ligne] * len(pas)
        survol["texte"] += [info] * len(pas)
    for typ in TYPES_ACL + sorted(set(traces) - set(TYPES_ACL)):   # ordre fixe des couleurs
        if typ in traces:
            t = traces[typ]
            fig.add_scatter(x=t["x"], y=t["y"], mode="lines+markers", name=typ, hoverinfo="skip",
                            line=dict(color=COULEURS_ACL.get(typ, ENCRE2), width=2),
                            marker=dict(symbol=t["symbole"], size=t["taille"], angleref="previous",
                                        color=COULEURS_ACL.get(typ, ENCRE2)))
    fig.add_scatter(x=etiquettes["x"], y=etiquettes["y"], mode="text", text=etiquettes["texte"],
                    textfont=dict(size=10, color=ENCRE2), hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=survol["x"], y=survol["y"], mode="markers", hovertext=survol["texte"],
                    hoverinfo="text", marker=dict(size=14, color="rgba(0,0,0,0)"),
                    showlegend=False)
    heures = m.heure.str[5:16].tolist()
    ticks = [i for i in range(n) if i == 0 or heures[i] != heures[i - 1]]
    fig.update_layout(height=max(320, 24 * n + 170), plot_bgcolor="white",
                      margin=dict(l=10, r=90, t=10, b=10), hovermode="closest",
                      legend=dict(orientation="h", yanchor="top", y=-0.01, x=0, title=None),
                      font=dict(size=12))
    fig.update_xaxes(tickvals=list(range(len(acteurs))), ticktext=acteurs, side="top",
                     tickangle=-35, range=[-0.6, len(acteurs) - 0.4], showgrid=False,
                     zeroline=False)
    fig.update_yaxes(autorange="reversed", tickvals=ticks, ticktext=[heures[i] for i in ticks],
                     showgrid=False, zeroline=False, title="heure simulée")
    return fig


@st.fragment(run_every=RAFRAICHIR)
def renifleur():
    st.caption("Chaque message ACL échangé par les agents JADE. Protocole Contract Net : une "
               "station incertaine envoie un **CFP** à ses voisines ; chacune répond **PROPOSE** "
               "(sa prévision) ou **REFUSE** (son capteur est défaillant) ; la station envoie "
               "**ACCEPT-PROPOSAL** aux voisines dont elle a utilisé la prévision dans son vote.")
    h = st.columns([1, 1, 3])
    n = h[0].selectbox("Messages lus", [300, 1000, 5000], index=1,
                       help="Les plus récents, depuis la fin du journal messages.jsonl")
    fige = h[1].toggle("Figer la liste", help="Arrête la mise à jour pour lire tranquillement")
    if fige and "messages_figes" in st.session_state:
        msgs = st.session_state["messages_figes"]
    else:
        msgs = pd.DataFrame(o.lire_fin(o.LIVE / "messages.jsonl", n))
        st.session_state["messages_figes"] = msgs
    if msgs.empty:
        lire_etat()
        return

    agents = sorted(set(msgs.emetteur) | {r for x in msgs.recepteur for r in x.split(",")})
    f = st.columns([2, 2, 2, 2, 3])
    emetteurs = f[0].multiselect("Émetteur", agents, placeholder="tous")
    recepteurs = f[1].multiselect("Récepteur", agents, placeholder="tous")
    types = f[2].multiselect("Type (performatif)",
                             [t for t in TYPES_ACL if t in set(msgs.type)], placeholder="tous")
    ontologies = f[3].multiselect("Ontologie", sorted(set(msgs.ontologie)), placeholder="toutes")
    texte = f[4].text_input("Recherche dans le contenu ou la conversation", key="recherche")

    m = msgs
    if emetteurs:
        m = m[m.emetteur.isin(emetteurs)]
    if recepteurs:
        m = m[m.recepteur.apply(lambda x: bool(set(x.split(",")) & set(recepteurs)))]
    if types:
        m = m[m.type.isin(types)]
    if ontologies:
        m = m[m.ontologie.isin(ontologies)]
    if texte:
        m = m[m.contenu.str.contains(texte, case=False, regex=False)
              | m.conversation.str.contains(texte, case=False, regex=False)]

    affichage = st.radio("Affichage", ["Diagramme de séquence", "Journal"], horizontal=True,
                         label_visibility="collapsed", key="affichage_messages")
    if affichage == "Diagramme de séquence":
        k = st.slider("Messages dans le diagramme (les plus récents après filtres)",
                      10, 200, 60, step=10, key="nb_diagramme")
        st.caption(f"{min(k, len(m))} messages sur les {len(m)} retenus par les filtres. "
                   "Le temps descend ; survolez une flèche pour lire le message. Pour suivre une "
                   "négociation, filtrez l'ontologie aide-prevision et une station, ou cherchez "
                   "l'identifiant de sa conversation (ex. aide-2016-07-22 20:00:00-Dongsi).")
        if len(m):
            st.plotly_chart(diagramme_sequence(m.tail(k)), width="stretch")
        return

    vue = pd.DataFrame({
        "Heure réelle": pd.to_datetime(m.t, utc=True).dt.tz_convert(FUSEAU)
        .dt.strftime("%H:%M:%S.%f").str[:-3],
        "Heure simulée": m.heure.str[:16],
        "Émetteur": m.emetteur,
        "Récepteur": m.recepteur.apply(
            lambda x: f"{len(x.split(','))} agents" if x.count(",") >= 4 else x),
        "Type": m.type,
        "Ontologie": m.ontologie,
        "Conversation": m.conversation,
        "Contenu": m.contenu,
    }).iloc[::-1]
    st.caption(f"{len(vue)} messages affichés sur les {len(msgs)} lus "
               f"(du plus récent au plus ancien). Cliquez sur une ligne pour voir son contenu.")
    sel = st.dataframe(vue, hide_index=True, width="stretch", height=420,
                       on_select="rerun", selection_mode="single-row", key="table_messages")
    lignes = sel.selection.rows if sel else []
    if lignes:
        choisi = vue.iloc[lignes[0]]
        st.markdown(f"**{choisi['Type']}** de **{choisi['Émetteur']}** à "
                    f"**{m.recepteur.iloc[::-1].iloc[lignes[0]]}** "
                    f"(ontologie {choisi['Ontologie']}, conversation {choisi['Conversation']})")
        try:
            st.json(json.loads(choisi["Contenu"]))
        except json.JSONDecodeError:   # contenu tronqué à 600 caractères dans le journal
            st.code(choisi["Contenu"])


with onglets[1]:
    renifleur()


# ====================================================================== onglet Agents

@st.fragment(run_every=RAFRAICHIR)
def surveillance():
    etat = lire_etat()
    if etat is None:
        return
    agents = etat["agents"]
    coord = agents.get("Coordinateur", {})

    lignes = [{
        "Agent": "Coordinateur", "Rôle": "coordinateur",
        "Entrée": f"{len(coord.get('stations_en_alerte', []))} stations en alerte",
        "Capteur": "", "Modèle": nom_modele(coord.get("modele", "")),
        "Dernière décision": coord.get("derniere_decision", ""),
        "Classes justes (locale → finale)": "",
    }]
    for s in STATIONS:
        a = agents.get(s, {})
        loc, fin = a.get("taux_juste_local"), a.get("taux_juste_final")
        lignes.append({
            "Agent": s, "Rôle": "station",
            "Entrée": "aucune valeur" if a.get("pm25_brut") is None
            else f"PM2.5 = {a['pm25_brut']:.0f} µg/m³",
            "Capteur": "⚠️ défaillant" if a.get("capteur") == "defaillant" else "✅ fiable",
            "Modèle": nom_modele(a.get("modele", "")),
            "Dernière décision": a.get("derniere_decision", ""),
            "Classes justes (locale → finale)":
                f"{loc:.0%} → {fin:.0%}" if loc is not None and fin is not None else "",
        })
    st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch",
                 height=hauteur_table(len(lignes)))
    st.caption("Classes justes : part des prévisions vérifiées (6 h plus tard) dont la classe "
               "était juste, avant le vote (locale) et après (finale). L'Horloge (rejeu du flux) "
               "et le ServiceModeles (appels à l'API) exécutent sans décider : ils ne sont pas listés.")

    choix = st.selectbox("Agent détaillé", ["Coordinateur"] + STATIONS, key="agent_detail")
    a = agents.get(choix, {})
    g, dr = st.columns(2)
    if choix == "Coordinateur":
        g.markdown("**État**")
        g.dataframe(pd.DataFrame({"": [
            "Modèle diffusé aux stations", "Choix du modèle", "Alerte ville",
            "Stations en alerte", "Heures traitées", "Changements de modèle"],
            "Valeur": [nom_modele(a.get("modele", "")),
                       "fixé par l'utilisateur" if a.get("modele_fixe") else "automatique",
                       "oui" if a.get("alerte_ville") else "non",
                       ", ".join(a.get("stations_en_alerte", [])) or "aucune",
                       str(a.get("heures_traitees", "")), str(a.get("changements_modele", ""))]}),
            hide_index=True, width="stretch")
        dr.markdown("**Entrées : bonnes classes sur les 72 dernières heures, par modèle**")
        scores = a.get("scores_72h", {})
        dr.dataframe(pd.DataFrame({"Modèle": [nom_modele(k) for k in scores],
                                   "Bonnes classes": list(scores.values())}),
                     hide_index=True, width="stretch",
                     column_config={"Bonnes classes": st.column_config.NumberColumn(format="percent")})
    else:
        p = a.get("derniere_prevision") or {}
        g.markdown("**Entrées et état**")
        g.dataframe(pd.DataFrame({"": [
            "PM2.5 reçu du capteur", "État du capteur", "PM2.5 retenu", "Modèle utilisé",
            "Prévision locale", "Aide demandée", "Prévision finale", "Alerte"],
            "Valeur": [
                "aucune valeur" if a.get("pm25_brut") is None else f"{a['pm25_brut']:.0f} µg/m³",
                (f"défaillant : {a.get('raison_capteur')}" if a.get("capteur") == "defaillant"
                 else "fiable"),
                "—" if p.get("pm25_retenu") is None else f"{p['pm25_retenu']:.0f} µg/m³",
                nom_modele(a.get("modele", "")),
                f"{libelle(p.get('classe_locale'))} (confiance {p.get('confiance_locale', 0):.0%})",
                "oui" if p.get("aide") else "non",
                f"{libelle(p.get('classe'))} (confiance {p.get('confiance', 0):.0%})",
                "oui" if p.get("alerte") else "non"]}),
            hide_index=True, width="stretch")
        dr.markdown("**Réputation des voisines** (fiabilité de leurs propositions passées)")
        rep = a.get("reputation_voisines", {})
        dr.dataframe(pd.DataFrame({"Voisine": list(rep), "Réputation": list(rep.values())})
                     .sort_values("Réputation", ascending=False),
                     hide_index=True, width="stretch",
                     column_config={"Réputation": st.column_config.NumberColumn(format="%.2f")})
        if p.get("votants"):
            dr.markdown("**Dernier vote** (poids = confiance × proximité × réputation)")
            dr.dataframe(pd.DataFrame(p["votants"]).rename(
                columns={"station": "Votant", "poids": "Poids"}),
                hide_index=True, width="stretch")

    st.markdown(f"**Décisions récentes de {choix}**")
    dec = pd.DataFrame(o.lire_fin(o.LIVE / "decisions.jsonl", 4000))
    if dec.empty:
        st.caption("Aucune décision pour l'instant.")
        return
    dec = dec[dec.agent == choix]
    sortes = sorted(set(dec.decision))
    garder = st.multiselect("Types de décision", sortes, placeholder="tous",
                            format_func=lambda x: DECISIONS.get(x, x), key="types_decision")
    if garder:
        dec = dec[dec.decision.isin(garder)]
    dec = dec.iloc[::-1].head(100)
    st.dataframe(pd.DataFrame({
        "Heure simulée": dec.heure.str[:16],
        "Décision": dec.decision.map(lambda x: DECISIONS.get(x, x)),
        "Raison": dec.raison,
        "Détails": dec.details.map(lambda x: json.dumps(x, ensure_ascii=False)),
    }), hide_index=True, width="stretch", height=320)


with onglets[2]:
    surveillance()


# ====================================================================== onglet Modèles

with onglets[3]:
    metriques = o.lire_json(o.RESULTATS / "metriques.json") or {}
    defaut = (o.lire_json(o.RACINE / "modeles" / "sauvegardes" / "defaut.json") or {}).get("defaut")
    ordre = ["persistance", "gradient_boosting", "lstm", "federe", "gnn", "gnn_ameliore",
             "ensemble", "final", "gnn_final", "gradient_boosting_final"]
    noms = sorted(metriques, key=lambda n: ordre.index(n) if n in ordre else len(ordre))
    lignes = []
    for nom in noms:
        m = metriques[nom]
        t, v = m.get("test") or {}, m.get("validation") or {}
        lignes.append({
            "Modèle": ("★ " if nom == defaut else "") + nom_modele(nom),
            "Utilisable par": "stations (agents)" if nom in o.MODELES_AGENTS else "central (12 stations)",
            "F1 macro validation": v.get("f1_macro"),
            "F1 macro test": t.get("f1_macro"),
            "Exactitude test": t.get("accuracy"),
            "AUC macro test": t.get("auc_macro"),
            "Rappel macro test": t.get("rappel_macro"),
            "Précision macro test": t.get("precision_macro"),
            "Description": m.get("description", ""),
        })
    if lignes:
        tableau = pd.DataFrame(lignes)
        for k in tableau.columns:
            if "test" in k or "validation" in k:
                tableau[k] = tableau[k].map(lambda x: "—" if x is None or pd.isna(x) else f"{x:.3f}")
        st.dataframe(tableau, hide_index=True, width="stretch", height=hauteur_table(len(lignes)))
        st.caption(
            "★ modèle par défaut (recommandé). Les modèles sont choisis sur la validation ; le test "
            "ne sert qu'à l'évaluation finale. Les modèles « final » sont réentraînés sur "
            "train + validation : ils n'ont donc pas de score de validation. Les stations n'utilisent "
            "que des modèles individuels (leurs propres données) ; les modèles centraux voient les "
            "12 stations et se comparent dans l'onglet Temps réel.")
    else:
        st.warning("resultats/metriques.json introuvable : lancez d'abord python -m modeles.evaluer.")
