import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from src.models.baselines.graph_utils import load_graph, batch_edges

class GATLSTM(nn.Module):
    def __init__(self, in_dim, horizon=1, hidden=64, heads=4, gat_layers=2, lstm_layers=1, target_idx=None, dropout=0.5,
                 **kwargs):
        super().__init__()
        edge_index, edge_weight, num_nodes = load_graph(weighted=True)
        self.num_nodes = num_nodes
        self.horizon = horizon
        self.target_idx = target_idx
        self.register_buffer("edge_index", edge_index)
        self.register_buffer("edge_weight", edge_weight)
        # Attention-based spatial learning
        self.gat = nn.ModuleList()
        dims = [in_dim] + [hidden] * gat_layers
        for i in range(gat_layers):
            self.gat.append(GATConv(in_channels=dims[i], out_channels=hidden // heads, heads=heads, concat=True, dropout=dropout, edge_dim=1, add_self_loops=True))
        self.dropout = nn.Dropout(dropout)
        # Shared temporal learning
        self.lstm = nn.LSTM(
            input_size=hidden,
            hidden_size=hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0
        )
        self.norm = nn.LayerNorm(hidden)
        # Prediction head
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, horizon * 2)
        )

    def forward(self, x):
        B, T, N, F_in = x.shape
        h = x.reshape(B * T * N, F_in)
        edge_index, edge_weight = batch_edges(self.edge_index, self.edge_weight, B * T, N)

        for layer in self.gat:
            h = layer(h, edge_index, edge_attr=edge_weight.unsqueeze(-1))
            h = F.relu(h)
            h = self.dropout(h)

        h = h.reshape(B, T, N, -1)
        h = h[:, :, self.target_idx, :]  # [B, T, hidden]  (target station only)

        out, _ = self.lstm(h)
        out = self.norm(out[:, -1, :])  # [B, hidden]
        out = self.head(out)  # [B, 2*H]
        return out.reshape(B, self.horizon, 2)  # [B, H, 2]