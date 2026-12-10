"""Modeles de prediction du PM2.5 a l'heure suivante.

Les deux modeles ont la meme taille (2 couches cachees de 64 unites + une tete
lineaire) et la meme entree (N stations x 4 features) ; la seule difference est
l'echange d'information entre stations voisines. La comparaison MLP / GCN
isole donc l'apport de la collaboration spatiale.

- NodeMLP     : modele individuel. Un MLP a poids partages est applique a
                chaque station independamment ; aucune information voisine.
- StationGCN  : modele collaboratif. Deux couches GCNConv (PyTorch Geometric)
                agregent les features de la station et de ses voisines.

Les deux modeles prennent un tenseur (B, N, 4) et renvoient (B, N) : le PM2.5
a t+1, normalise (z-score avec la moyenne / l'ecart-type du train).
"""
import torch
from torch import nn
from torch_geometric.nn import GCNConv


class NodeMLP(nn.Module):
    def __init__(self, in_dim=4, hidden=64, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class StationGCN(nn.Module):
    def __init__(self, edge_index, num_nodes, in_dim=4, hidden=64, dropout=0.1, skip=False):
        super().__init__()
        self.num_nodes = int(num_nodes)
        self.skip = skip
        self.register_buffer("edge_index", edge_index.clone().long())
        self.conv1 = GCNConv(in_dim, hidden)   # ajoute les boucles propres + normalisation symetrique
        self.conv2 = GCNConv(hidden, hidden)
        # skip=True : la tete recoit aussi les features propres de la station
        self.head = nn.Linear(hidden + (in_dim if skip else 0), 1)
        self.dropout = nn.Dropout(dropout)
        self._batched = {}

    def _edges(self, batch_size, device):
        """Replique le graphe `batch_size` fois (un graphe par heure du batch)."""
        key = (batch_size, str(device))
        if key not in self._batched:
            n_edges = self.edge_index.shape[1]
            offsets = torch.arange(batch_size, device=device).repeat_interleave(n_edges)
            self._batched[key] = (self.edge_index.repeat(1, batch_size)
                                  + offsets * self.num_nodes)
        return self._batched[key]

    def forward(self, x):
        batch, n, features = x.shape
        edges = self._edges(batch, x.device)
        h = x.reshape(batch * n, features)
        h = self.dropout(torch.relu(self.conv1(h, edges)))
        h = self.dropout(torch.relu(self.conv2(h, edges)))
        if self.skip:
            h = torch.cat([h, x.reshape(batch * n, features)], dim=1)
        return self.head(h).reshape(batch, n)


def build_model(kind, edge_index, num_nodes, hidden=64, dropout=0.1, in_dim=4):
    if kind == "mlp":
        return NodeMLP(in_dim, hidden, dropout)
    if kind == "gcn":
        return StationGCN(edge_index, num_nodes, in_dim, hidden, dropout)
    if kind == "gcn_skip":
        return StationGCN(edge_index, num_nodes, in_dim, hidden, dropout, skip=True)
    raise ValueError(f"Modele inconnu : {kind!r}")


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
