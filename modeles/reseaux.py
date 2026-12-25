"""Réseaux de neurones.

- LSTMStation : modèle INDIVIDUEL. Un LSTM lit les 24 dernières heures d'une station et
  donne les scores des 6 classes à +6 h. Les mêmes poids servent pour toutes les stations.
- GNNTemporel : modèle COLLABORATIF. Le même encodeur LSTM résume l'historique de chaque
  station, puis deux couches de convolution de graphe (GCN) mélangent les résumés des
  stations voisines, pondérés par la distance. Seule différence avec le LSTM : l'échange
  d'information entre voisins. La comparaison LSTM / GNN mesure donc l'apport du graphe.

Les deux renvoient des logits (scores avant softmax).
"""
import torch
from torch import nn
from torch_geometric.nn import GCNConv

from .donnees import N_CLASSES


class Encodeur(nn.Module):
    """(B, 24, F) -> (B, H) : état caché final du LSTM."""

    def __init__(self, n_features, cache, couches, dropout):
        super().__init__()
        self.lstm = nn.LSTM(n_features, cache, num_layers=couches, batch_first=True,
                            dropout=dropout if couches > 1 else 0.0)

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return h[-1]


class LSTMStation(nn.Module):
    def __init__(self, n_features, cache=64, couches=1, dropout=0.2):
        super().__init__()
        self.encodeur = Encodeur(n_features, cache, couches, dropout)
        self.tete = nn.Sequential(nn.Dropout(dropout), nn.Linear(cache, N_CLASSES))

    def forward(self, x):                       # x : (B, 24, F)
        return self.tete(self.encodeur(x))      # (B, 6)


class GNNTemporel(nn.Module):
    """Options (testées une par une sur la validation, voir modeles/ameliorer.py) :
    - vent       : le poids d'une arête j -> i est multiplié par (1 + a) / 2, où a est le
                   cosinus entre le vent moyen des 6 dernières heures à la station j et la
                   direction j -> i (a = 1 : le vent pousse l'air de j vers i).
    - station    : un petit vecteur appris par station (8 valeurs), ajouté à l'entrée,
                   pour les particularités locales.
    - multitache : une deuxième tête prédit aussi le PM2.5 à +6 h (régression). Cela
                   apprend au modèle que les classes sont ordonnées et donne MAE / RMSE.
    """

    def __init__(self, n_features, edge_index, edge_weight, n_stations,
                 cache=64, couches=1, dropout=0.2, fenetre=24, vent=False, station=False,
                 multitache=False, orientation=None, i_vent=(None, None)):
        super().__init__()
        self.n = int(n_stations)
        self.fenetre = fenetre
        self.vent, self.station, self.multitache = vent, station, multitache
        self.register_buffer("edge_index", edge_index.clone().long())
        self.register_buffer("edge_weight", edge_weight.clone().float())
        if vent:
            self.register_buffer("orientation", orientation.clone().float())
            self.i_sin, self.i_cos = i_vent
        entree = n_features
        if station:
            self.plongement = nn.Embedding(self.n, 8)
            entree += 8
        self.encodeur = Encodeur(entree, cache, couches, dropout)
        self.gcn1 = GCNConv(cache, cache)       # ajoute la boucle propre, normalisation symétrique
        self.gcn2 = GCNConv(cache, cache)
        self.dropout = nn.Dropout(dropout)
        # la tête voit le résumé propre de la station ET le message des voisins
        self.tete = nn.Linear(2 * cache, N_CLASSES)
        if multitache:
            self.tete_reg = nn.Linear(2 * cache, 1)
        self._cache_aretes = {}

    def _aretes(self, b):
        """Répète le graphe b fois : une copie par heure du lot."""
        if b not in self._cache_aretes:
            e = self.edge_index.shape[1]
            decal = torch.arange(b, device=self.edge_index.device).repeat_interleave(e) * self.n
            self._cache_aretes[b] = (self.edge_index.repeat(1, b) + decal,
                                     self.edge_weight.repeat(b))
        return self._cache_aretes[b]

    def _poids_vent(self, x):
        """(B*E,) : poids de distance modulés par l'alignement du vent à la station source."""
        src = self.edge_index[0]
        # wd = direction d'OÙ vient le vent : l'air va donc vers -(sin, cos)
        vers = -torch.stack([x[:, -6:, :, self.i_sin].mean(1),
                             x[:, -6:, :, self.i_cos].mean(1)], -1)          # (B, N, 2)
        a = (vers[:, src] * self.orientation).sum(-1).clamp(-1, 1)           # (B, E)
        return (self.edge_weight * (1 + a) / 2).reshape(-1)

    def forward_complet(self, x):               # x : (B, L, N, F)
        x = x[:, -self.fenetre:]
        b, l, n, f = x.shape
        seq = x.permute(0, 2, 1, 3)                                         # (B, N, L, F)
        if self.station:
            e = self.plongement.weight[None, :, None, :].expand(b, n, l, -1)
            seq = torch.cat([seq, e], -1)
        h = self.encodeur(seq.reshape(b * n, l, -1))                        # (B*N, H)
        ei, ew = self._aretes(b)
        if self.vent:
            ew = self._poids_vent(x)
        g = self.dropout(torch.relu(self.gcn1(h, ei, ew)))
        g = self.dropout(torch.relu(self.gcn2(g, ei, ew)))
        z = torch.cat([h, g], dim=1)
        logits = self.tete(z).reshape(b, n, N_CLASSES)
        reg = self.tete_reg(z).reshape(b, n) if self.multitache else None
        return logits, reg

    def forward(self, x):
        return self.forward_complet(x)[0]


def nb_parametres(modele):
    return sum(p.numel() for p in modele.parameters() if p.requires_grad)
