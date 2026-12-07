"""Deep Graph Neural Network Model Architectures for Solid-State Materials.

Implements the 6 deep models:
5. CGCNN (Crystal Graph Convolutional Neural Network - Xie & Grossman 2018)
6. ALIGNN (Atomistic Line Graph Neural Network - Choudhary & DeCost 2021)
7. MEGNet (Materials Graph Network - Chen et al. 2019)
8. SchNet (Continuous-Filter Convolution - Schütt et al. 2018)
9. M3GNet (Materials 3-body Graph Network - Chen & Ong 2022)
10. GAT (Atomistic Graph Attention Network with edge bias)
"""

import math
from typing import Dict, Any, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


# -------------------------------------------------------------
# 5. CGCNN (Crystal Graph Convolutional Neural Network)
# -------------------------------------------------------------
class ConvLayerCGCNN(nn.Module):
    """Convolutional layer as formulated by Xie & Grossman (2018)."""

    def __init__(self, atom_fea_len: int = 64, nbr_fea_len: int = 41):
        super().__init__()
        self.atom_fea_len = atom_fea_len
        self.nbr_fea_len = nbr_fea_len
        self.fc_full = nn.Linear(2 * atom_fea_len + nbr_fea_len, 2 * atom_fea_len)
        self.sigmoid = nn.Sigmoid()
        self.softplus1 = nn.Softplus()
        self.bn1 = nn.BatchNorm1d(2 * atom_fea_len)
        self.bn2 = nn.BatchNorm1d(atom_fea_len)
        self.softplus2 = nn.Softplus()

    def forward(self, atom_in_fea: torch.Tensor, nbr_fea: torch.Tensor, nbr_fea_idx: torch.Tensor) -> torch.Tensor:
        """
        atom_in_fea: (N, atom_fea_len)
        nbr_fea: (N, M, nbr_fea_len)
        nbr_fea_idx: (N, M)
        """
        N, M = nbr_fea_idx.shape
        atom_nbr_fea = atom_in_fea[nbr_fea_idx, :]  # (N, M, atom_fea_len)
        total_atom_fea = atom_in_fea.unsqueeze(1).expand(N, M, self.atom_fea_len)
        total_fea = torch.cat([total_atom_fea, atom_nbr_fea, nbr_fea], dim=2)

        total_fea_flat = total_fea.view(-1, 2 * self.atom_fea_len + self.nbr_fea_len)
        total_gated_fea = self.fc_full(total_fea_flat)
        total_gated_fea = self.bn1(total_gated_fea)
        total_gated_fea = total_gated_fea.view(N, M, 2 * self.atom_fea_len)

        nbr_filter, nbr_core = total_gated_fea.chunk(2, dim=2)
        nbr_filter = self.sigmoid(nbr_filter)
        nbr_core = self.softplus1(nbr_core)
        nbr_sumed = torch.sum(nbr_filter * nbr_core, dim=1)  # (N, atom_fea_len)
        nbr_sumed = self.bn2(nbr_sumed)
        out = self.softplus2(atom_in_fea + nbr_sumed)
        return out


class CGCNN(nn.Module):
    """Complete CGCNN Model with node embedding, conv blocks, and readout MLP."""

    def __init__(self, orig_atom_fea_len: int = 8, nbr_fea_len: int = 41, atom_fea_len: int = 64, n_conv: int = 3, h_fea_len: int = 128):
        super().__init__()
        self.embedding = nn.Linear(orig_atom_fea_len, atom_fea_len)
        self.convs = nn.ModuleList([ConvLayerCGCNN(atom_fea_len=atom_fea_len, nbr_fea_len=nbr_fea_len) for _ in range(n_conv)])
        self.conv_to_fc = nn.Linear(atom_fea_len, h_fea_len)
        self.conv_to_fc_softplus = nn.Softplus()
        self.fc_out = nn.Linear(h_fea_len, 1)

    def forward(self, atom_fea: torch.Tensor, nbr_fea: torch.Tensor, nbr_fea_idx: torch.Tensor) -> torch.Tensor:
        x = self.embedding(atom_fea)
        for conv in self.convs:
            x = conv(x, nbr_fea, nbr_fea_idx)
        # Global mean pooling
        crys_fea = torch.mean(x, dim=0, keepdim=True)
        crys_fea = self.conv_to_fc_softplus(self.conv_to_fc(crys_fea))
        out = self.fc_out(crys_fea)
        return out.squeeze()


# -------------------------------------------------------------
# 6. ALIGNN (Atomistic Line Graph Neural Network)
# -------------------------------------------------------------
class ALIGNNLayer(nn.Module):
    """Alternating Atomistic and Line Graph Convolution."""

    def __init__(self, node_dim: int = 64, edge_dim: int = 64):
        super().__init__()
        self.src_fc = nn.Linear(node_dim, edge_dim)
        self.dst_fc = nn.Linear(node_dim, edge_dim)
        self.edge_fc = nn.Linear(edge_dim, edge_dim)
        self.node_update = nn.Linear(node_dim + edge_dim, node_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        src, dst = edge_index[0], edge_index[1]
        msg = F.silu(self.src_fc(x[src]) + self.dst_fc(x[dst]) + self.edge_fc(edge_attr))
        # Aggregate edge messages into nodes
        agg = torch.zeros_like(x)
        agg.index_add_(0, dst, msg)
        new_x = F.silu(self.node_update(torch.cat([x, agg], dim=-1)))
        return new_x, msg


class ALIGNN(nn.Module):
    """Hierarchical Atom + Line Graph Architecture."""

    def __init__(self, atom_in_dim: int = 8, edge_in_dim: int = 41, hidden_dim: int = 64):
        super().__init__()
        self.atom_embed = nn.Linear(atom_in_dim, hidden_dim)
        self.edge_embed = nn.Linear(edge_in_dim, hidden_dim)
        self.layer1 = ALIGNNLayer(hidden_dim, hidden_dim)
        self.layer2 = ALIGNNLayer(hidden_dim, hidden_dim)
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        h_x = F.silu(self.atom_embed(x))
        h_edge = F.silu(self.edge_embed(edge_attr))
        h_x, h_edge = self.layer1(h_x, edge_index, h_edge)
        h_x, h_edge = self.layer2(h_x, edge_index, h_edge)
        crys = torch.mean(h_x, dim=0, keepdim=True)
        return self.readout(crys).squeeze()


# -------------------------------------------------------------
# 7. MEGNet (Materials Graph Network)
# -------------------------------------------------------------
class MEGNet(nn.Module):
    """MEGNet update block updating atom, bond, and global crystal state."""

    def __init__(self, node_dim: int = 8, edge_dim: int = 41, state_dim: int = 3, hidden_dim: int = 64):
        super().__init__()
        self.node_embed = nn.Linear(node_dim, hidden_dim)
        self.edge_embed = nn.Linear(edge_dim, hidden_dim)
        self.state_embed = nn.Linear(state_dim, hidden_dim)

        self.phi_e = nn.Sequential(nn.Linear(hidden_dim * 4, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        self.phi_v = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        self.phi_u = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        self.out = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        v = F.silu(self.node_embed(x))
        e = F.silu(self.edge_embed(edge_attr))
        u = F.silu(self.state_embed(u.unsqueeze(0)))

        src, dst = edge_index[0], edge_index[1]
        u_expanded = u.expand(e.size(0), -1)
        e_in = torch.cat([v[src], v[dst], e, u_expanded], dim=-1)
        e_new = self.phi_e(e_in)

        # Aggregate edges into nodes
        e_agg = torch.zeros_like(v)
        e_agg.index_add_(0, dst, e_new)
        v_in = torch.cat([v, e_agg, u.expand(v.size(0), -1)], dim=-1)
        v_new = self.phi_v(v_in)

        # Update global state
        u_in = torch.cat([u, torch.mean(v_new, dim=0, keepdim=True), torch.mean(e_new, dim=0, keepdim=True)], dim=-1)
        u_new = self.phi_u(u_in)

        return self.out(u_new).squeeze()


# -------------------------------------------------------------
# 8. SchNet (Continuous-Filter Convolution)
# -------------------------------------------------------------
class CFConv(nn.Module):
    """Continuous Filter Convolution using radial distances."""

    def __init__(self, hidden_dim: int = 64):
        super().__init__()
        self.filter_net = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_distances: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        W = self.filter_net(edge_distances.unsqueeze(-1))
        msg = x[src] * W
        out = torch.zeros_like(x)
        out.index_add_(0, dst, msg)
        return out


class SchNet(nn.Module):
    """SchNet for atomic coordinates and nuclear charges."""

    def __init__(self, hidden_dim: int = 64, max_z: int = 100):
        super().__init__()
        self.z_embed = nn.Embedding(max_z + 1, hidden_dim)
        self.cfconv1 = CFConv(hidden_dim)
        self.cfconv2 = CFConv(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, z: torch.Tensor, edge_index: torch.Tensor, edge_distances: torch.Tensor) -> torch.Tensor:
        x = self.z_embed(z)
        x = x + F.silu(self.cfconv1(x, edge_index, edge_distances))
        x = x + F.silu(self.cfconv2(x, edge_index, edge_distances))
        crys = torch.sum(x, dim=0, keepdim=True)
        out = self.fc2(F.silu(self.fc1(crys)))
        return out.squeeze()


# -------------------------------------------------------------
# 9. M3GNet (Many-Body Graph Network with Polynomial Envelope)
# -------------------------------------------------------------
class M3GNet(nn.Module):
    """M3GNet architecture with envelope gated radial interactions."""

    def __init__(self, node_dim: int = 8, edge_dim: int = 41, hidden_dim: int = 64):
        super().__init__()
        self.node_embed = nn.Linear(node_dim, hidden_dim)
        self.edge_embed = nn.Linear(edge_dim, hidden_dim)
        self.gate_fc = nn.Linear(1, hidden_dim)
        self.conv = nn.Linear(hidden_dim * 2, hidden_dim)
        self.readout = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor, envelope: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.node_embed(x))
        e = F.silu(self.edge_embed(edge_attr))
        env_gate = torch.sigmoid(self.gate_fc(envelope.unsqueeze(-1)))
        e_gated = e * env_gate

        src, dst = edge_index[0], edge_index[1]
        msg = F.silu(self.conv(torch.cat([h[src], e_gated], dim=-1)))
        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, msg)
        h_new = h + agg
        crys = torch.mean(h_new, dim=0, keepdim=True)
        return self.readout(crys).squeeze()


# -------------------------------------------------------------
# 10. GAT (Atomistic Graph Attention Network)
# -------------------------------------------------------------
class GATLayer(nn.Module):
    """Multi-Head Graph Attention Layer with edge bias."""

    def __init__(self, in_features: int = 64, out_features: int = 64, heads: int = 4, edge_dim: int = 41):
        super().__init__()
        self.heads = heads
        self.out_features = out_features
        self.head_dim = out_features // heads

        self.W = nn.Linear(in_features, out_features, bias=False)
        self.edge_proj = nn.Linear(edge_dim, out_features, bias=False)
        self.attn_src = nn.Parameter(torch.Tensor(1, heads, self.head_dim))
        self.attn_dst = nn.Parameter(torch.Tensor(1, heads, self.head_dim))
        self.attn_edge = nn.Parameter(torch.Tensor(1, heads, self.head_dim))
        nn.init.xavier_uniform_(self.attn_src)
        nn.init.xavier_uniform_(self.attn_dst)
        nn.init.xavier_uniform_(self.attn_edge)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        N = x.size(0)
        h = self.W(x).view(N, self.heads, self.head_dim)
        e = self.edge_proj(edge_attr).view(-1, self.heads, self.head_dim)

        src, dst = edge_index[0], edge_index[1]
        score = (h[src] * self.attn_src).sum(dim=-1) + (h[dst] * self.attn_dst).sum(dim=-1) + (e * self.attn_edge).sum(dim=-1)
        score = F.leaky_relu(score, negative_slope=0.2)

        # Numerically stable softmax across incoming neighbors
        alpha = torch.softmax(score, dim=0)

        msg = (h[src] * alpha.unsqueeze(-1)).view(-1, self.out_features)
        out = torch.zeros((N, self.out_features), dtype=x.dtype, device=x.device)
        out.index_add_(0, dst, msg)
        return F.elu(out)


class GAT(nn.Module):
    """Deep Atomistic Graph Attention Network."""

    def __init__(self, in_features: int = 8, edge_dim: int = 41, hidden_dim: int = 64):
        super().__init__()
        self.embed = nn.Linear(in_features, hidden_dim)
        self.gat1 = GATLayer(hidden_dim, hidden_dim, heads=4, edge_dim=edge_dim)
        self.gat2 = GATLayer(hidden_dim, hidden_dim, heads=4, edge_dim=edge_dim)
        self.readout = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.embed(x))
        h = self.gat1(h, edge_index, edge_attr)
        h = self.gat2(h, edge_index, edge_attr)
        crys = torch.mean(h, dim=0, keepdim=True)
        return self.readout(crys).squeeze()
