# -*- coding: utf-8 -*-
# @Time     : 2024/5/31 下午10:11
# @Author   : joker
# @Email    : gryshr@163.com
# @File     : geoattn.py.py
# @Project  : Molecular_HyperGraph
from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.nn import MessagePassing
from .layers import (VecLayerNorm, act_class_mapping, CosineCutoff, Distance,
                     ExpNormalSmearing, NeighborEmbedding, EdgeEmbedding, Sphere)
from torch_scatter import scatter


class Geoattn(MessagePassing):
    r"""
    The Class from the VisNet
    """
    def __init__(
            self,
            args,
            last_layer=False
    ):
        super(Geoattn, self).__init__(aggr='add', node_dim=0)
        assert args.emb_dim % args.num_heads == 0, (
            f"The number of hidden channels ({args.embedding_dim}) "
            f"must be evenly divisible by the number of "
            f"attention heads ({args.num_heads})"
        )

        self.num_head = args.num_heads
        self.embedding_dim = args.emb_dim
        self.head_dim = self.embedding_dim // self.num_head
        self.last_layer = last_layer

        self.norm = nn.LayerNorm(self.embedding_dim)
        self.vec_norm = VecLayerNorm(self.embedding_dim, trainable=args.trainable_vecnorm, norm_type=args.vecnorm_type)
        self.act = act_class_mapping[args.act.lower()]()
        self.att_act = act_class_mapping[args.att_act.lower()]()

        self.cutoff = CosineCutoff(cutoff_lower=args.cutoff_min, cutoff_upper=args.cutoff_max)

        self.vec_proj = nn.Linear(self.embedding_dim, self.embedding_dim * 3, bias=False)
        self.q_proj = nn.Linear(self.embedding_dim, self.embedding_dim)
        self.k_proj = nn.Linear(self.embedding_dim, self.embedding_dim)
        self.v_proj = nn.Linear(self.embedding_dim, self.embedding_dim)
        self.dk_proj = nn.Linear(self.embedding_dim, self.embedding_dim)
        self.dv_proj = nn.Linear(self.embedding_dim, self.embedding_dim)

        self.s_proj = nn.Linear(self.embedding_dim, self.embedding_dim * 2)

        if not self.last_layer:
            self.f_proj = nn.Linear(self.embedding_dim, self.embedding_dim * 2)
            self.w_src_proj = nn.Linear(self.embedding_dim, self.embedding_dim, bias=False)
            self.w_trg_proj = nn.Linear(self.embedding_dim, self.embedding_dim, bias=False)

            self.t_src_proj = nn.Linear(self.embedding_dim, self.embedding_dim, bias=False)
            self.t_trg_proj = nn.Linear(self.embedding_dim, self.embedding_dim, bias=False)

        self.o_proj = nn.Linear(self.embedding_dim, self.embedding_dim * 3)

        self.reset_parameters()

    def reset_parameters(self):
        self.norm.reset_parameters()
        self.vec_norm.reset_parameters()
        nn.init.xavier_uniform_(self.q_proj.weight)
        self.q_proj.bias.data.fill_(0)
        nn.init.xavier_uniform_(self.k_proj.weight)
        self.k_proj.bias.data.fill_(0)
        nn.init.xavier_uniform_(self.v_proj.weight)
        self.v_proj.bias.data.fill_(0)
        nn.init.xavier_uniform_(self.o_proj.weight)
        self.o_proj.bias.data.fill_(0)
        nn.init.xavier_uniform_(self.s_proj.weight)
        self.s_proj.bias.data.fill_(0)

        if not self.last_layer:
            nn.init.xavier_uniform_(self.f_proj.weight)
            self.f_proj.bias.data.fill_(0)
            nn.init.xavier_uniform_(self.w_src_proj.weight)
            nn.init.xavier_uniform_(self.w_trg_proj.weight)

        nn.init.xavier_uniform_(self.vec_proj.weight)
        nn.init.xavier_uniform_(self.dk_proj.weight)
        self.dk_proj.bias.data.fill_(0)
        nn.init.xavier_uniform_(self.dv_proj.weight)
        self.dv_proj.bias.data.fill_(0)

    @staticmethod
    def vector_rejection(vec, d_ij):
        vec_proj = (vec * d_ij.unsqueeze(2)).sum(dim=1, keepdim=True)
        return vec - vec_proj * d_ij.unsqueeze(2)

    def forward(self, x, vec, edge_index, r_ij, f_ij, d_ij):
        # x: x, vec: zeros, edge_index: edge_index, edge_weight: r_ij, edge_attr: f_ij, edge_vec: d_ij
        x = self.norm(x)
        vec = self.vec_norm(vec)

        q = self.q_proj(x).reshape(-1, self.num_head, self.head_dim)
        k = self.k_proj(x).reshape(-1, self.num_head, self.head_dim)
        v = self.v_proj(x).reshape(-1, self.num_head, self.head_dim)

        dk = self.act(self.dk_proj(f_ij)).reshape(-1, self.num_head, self.head_dim)
        dv = self.act(self.dv_proj(f_ij)).reshape(-1, self.num_head, self.head_dim)

        vec1, vec2, vec3 = torch.split(self.vec_proj(vec), self.embedding_dim, dim=-1)
        vec_dot = (vec1 * vec2).sum(dim=1)

        x, vec_out = self.propagate(edge_index, q=q, k=k, v=v, dk=dk, dv=dv, vec=vec, r_ij=r_ij, d_ij=d_ij, size=None)

        o1, o2, o3 = torch.split(self.o_proj(x), self.embedding_dim, dim=1)

        dx = vec_dot * o2 + o3
        dvec = vec3 * o1.unsqueeze(1) + vec_out
        # df_ij = self.edge_updater(edge_index, vec=vec, d_ij=d_ij, f_ij=f_ij)
        if not self.last_layer:
            # edge_updater_type: (vec: Tensor, d_ij: Tensor, f_ij: Tensor)
            df_ij = self.edge_updater(edge_index, vec=vec, d_ij=d_ij, f_ij=f_ij)
            return dx, dvec, df_ij
        else:
            return dx, dvec, None

    def message(self, q_i, k_j, v_j, vec_j, dk, dv, r_ij, d_ij):
        attn = (q_i * k_j * dk).sum(dim=-1)
        attn = self.att_act(attn) * self.cutoff(r_ij).unsqueeze(1)

        v_j = v_j * dv
        v_j = (v_j * attn.unsqueeze(2)).view(-1, self.embedding_dim)

        s1, s2 = torch.split(self.act(self.s_proj(v_j)), self.embedding_dim, dim=1)
        vec_j = vec_j * s1.unsqueeze(1) + s2.unsqueeze(1) * d_ij.unsqueeze(2)
        return v_j, vec_j

    def aggregate(self, features: [Tensor, Tensor], index: Tensor,
                  ptr: Optional[Tensor] = None,
                  dim_size: Optional[int] = None):
        x, vec = features
        x = scatter(x, index, dim=self.node_dim, dim_size=dim_size)
        vec = scatter(vec, index=index, dim=self.node_dim, dim_size=dim_size)
        return x, vec

    def update(self, inputs: Tuple[torch.Tensor, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        return inputs

    def edge_update(self, vec_i, vec_j, d_ij, f_ij):
        # vector rejection eq(3)
        w1 = self.vector_rejection(self.w_trg_proj(vec_i), d_ij)
        w2 = self.vector_rejection(self.w_src_proj(vec_j), -d_ij)
        w_dot = (w1 * w2).sum(dim=1)

        # vector rejection eq(5)
        t1 = self.vector_rejection(self.t_trg_proj(vec_i), d_ij)
        t2 = self.vector_rejection(self.t_src_proj(vec_i), -d_ij)

        t_dot = (t1 * t2).sum(dim=1)
        f1, f2 = torch.split(self.act(self.f_proj(f_ij)), self.embedding_dim, dim=-1)

        return f1 * w_dot + f2 * t_dot


class Geometric(nn.Module):
    def __init__(self, args):
        super(Geometric, self).__init__()
        self.embedding_dim = args.model.emb_dim
        self.cutoff_max = args.model.cutoff_max
        self.cutoff_min = args.model.cutoff_min
        self.max_num_neighbors = args.model.max_num_neighbors
        self.rbf_num = args.model.num_rbf
        self.lmax = args.model.l_max
        self.max_z = args.model.max_z
        self.distance = Distance(self.cutoff_max, self.max_num_neighbors, loop=True)
        self.distance_expansion = ExpNormalSmearing(self.cutoff_min, self.cutoff_max, self.rbf_num, True)
        self.neighbor_embedding = NeighborEmbedding(self.embedding_dim, self.rbf_num, self.cutoff_max, self.cutoff_min, self.max_z).jittable()
        self.edge_embedding = EdgeEmbedding(self.rbf_num, self.embedding_dim).jittable()
        self.sphere = Sphere(l=self.lmax)

        self.reset_parameters()

    def reset_parameters(self):
        self.distance_expansion.reset_parameters()
        self.neighbor_embedding.reset_parameters()
        self.edge_embedding.reset_parameters()

    def forward(self, geo, x, a_scope, edge_index):
        z, pos, fragment_ap, f_fragment, frag_scope = geo

        hedge_weight, hedge_vec = self.distance(pos, a_scope, edge_index)

        # scale -> Invariance
        hedge_attr = self.distance_expansion(hedge_weight)
        hmask = edge_index[0] != edge_index[1]
        hedge_vec[hmask] = hedge_vec[hmask] / torch.norm(hedge_vec[hmask], dim=1).unsqueeze(1)
        hedge_vec = self.sphere(hedge_vec)

        _x = self.neighbor_embedding(z, x, edge_index, hedge_weight, hedge_attr)
        h_vec = torch.zeros(_x.size(0), ((self.lmax + 1) ** 2) - 1, _x.size(1), device=_x.device)
        h_edge_attr = self.edge_embedding(edge_index, hedge_attr, _x)

        return _x, h_vec, hedge_weight, h_edge_attr, hedge_vec