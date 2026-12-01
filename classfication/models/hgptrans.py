# -*- coding: utf-8 -*-
# @Time     : 2024/8/6 下午7:59
# @Author   : joker
# @Email    : gryshr@163.com
# @File     : hgptrans.py
# @Project  : Molecular_HyperGraph
from argparse import Namespace
import torch
import torch.nn as nn
import torch.nn.functional as F
from dhg.nn import GCNConv, UniGATConv
from .layers import FFN, act_class_mapping, VecLayerNorm
from .geoattn import Geoattn
from utils import split_2d_squeeze, pad_atom2d_unsqueeze


class HGeoPTrans(nn.Module):
    def __init__(self, args=None):
        super(HGeoPTrans, self).__init__()
        self.args = args
        self.task_type = args.train.task_type
        self.num_layers = args.model.num_layers
        self.num_heads = args.model.num_heads
        self.emb_dim = args.model.emb_dim
        self.hidden_dim = args.model.hidden_dim

        self.bns = nn.ModuleList()
        self.geo_layers = nn.ModuleList()
        self.norm = nn.LayerNorm(self.emb_dim)
        self.dropout = args.model.node_dropout

        for i in range(self.num_layers):
            self.bns.append(nn.LayerNorm(self.emb_dim))
            if i < self.num_layers - 1:
                self.geo_layers.append(Geoattn(args.model, last_layer=False))
            else:
                self.geo_layers.append(Geoattn(args.model, last_layer=True))

        self.act = act_class_mapping[args.model.act.lower()]()

        self.layer_x = nn.Linear(self.emb_dim * (self.num_layers + 1), self.emb_dim)
        self.vec_out_norm = VecLayerNorm(self.emb_dim, trainable=args.model.trainable_vecnorm,
                                         norm_type=args.model.vecnorm_type)
        self.reset_parameters()

    def reset_parameters(self):
        self.norm.reset_parameters()

        for bn in self.bns:
            bn.reset_parameters()

        nn.init.xavier_uniform_(self.layer_x.weight)
        self.layer_x.bias.data.fill_(0)

    def forward(self, f_atoms, fp_atoms, graph, hedge, scope, geo_data, edge_index, is_training):
        geo_x, vec, hedge_weight, h_edge_attr, hedge_vec = geo_data

        f_atoms = self.norm(f_atoms + geo_x)
        layer_x = [f_atoms]

        for i in range(self.num_layers):
            dx, d_vec, d_edge_attr = self.geo_layers[i](f_atoms, vec, edge_index, hedge_weight, h_edge_attr, hedge_vec)

            f_atoms = dx + layer_x[-1] + f_atoms
            vec = vec + d_vec
            if d_edge_attr is not None:
                h_edge_attr = h_edge_attr + d_edge_attr

            f_atoms = self.bns[i](f_atoms)
            f_atoms = self.act(f_atoms)
            f_atoms = F.dropout(f_atoms, p=self.dropout, training=is_training)
            layer_x.append(f_atoms)

        out_atoms = torch.cat(layer_x, dim=-1)
        out_atoms = self.layer_x(out_atoms)

        d_vec = self.vec_out_norm(vec)
        return out_atoms, d_vec


class HGPTrans(nn.Module):
    r"""
    The class implements tradition transformer. the atoms and bonds have padding.
    """
    def __init__(self, args=None):
        super(HGPTrans, self).__init__()
        self.args = args
        self.task_type = args.train.task_type
        self.num_layers = args.model.num_layers
        self.num_heads = args.model.num_heads
        self.emb_dim = args.model.emb_dim
        self.hidden_dim = args.model.hidden_dim

        self.bns = nn.ModuleList()
        self.HGTran_blocks = nn.ModuleList()
        self.norm = nn.LayerNorm(self.emb_dim)
        self.dropout = args.model.node_dropout

        for i in range(self.num_layers):
            self.HGTran_blocks.append(HGPTranBlock(args, self.emb_dim, self.hidden_dim, self.num_heads))
            self.bns.append(nn.LayerNorm(self.emb_dim))
        self.act = act_class_mapping[args.model.act.lower()]()

        if self.args.model.conv == "HGCN":
            # atom conv learning structure
            self.graph_conv = UniGATConv(self.emb_dim, self.emb_dim)
        elif self.args.model.conv == "GCN":
            self.graph_conv = GCNConv(self.emb_dim, self.emb_dim)

        self.layer_x = nn.Linear(self.emb_dim * (self.num_layers + 1), self.emb_dim)
        self.layer_e = nn.Linear(self.emb_dim * (self.num_layers + 1), self.emb_dim)
        self.reset_parameters()

    def reset_parameters(self):
        self.norm.reset_parameters()

        for bn in self.bns:
            bn.reset_parameters()

        nn.init.xavier_uniform_(self.layer_x.weight)
        self.layer_x.bias.data.fill_(0)

        nn.init.xavier_uniform_(self.layer_e.weight)
        self.layer_e.bias.data.fill_(0)

    def forward(self, f_atoms, fp_atoms, graph, hedge, scope, is_training):
        a_scope, hedge_num = scope
        f_atoms = self.norm(f_atoms)
        B, nq, D = fp_atoms.shape
        layer_x = [f_atoms]
        layer_e = [split_2d_squeeze(hedge, hedge_num)]

        for i in range(self.num_layers):
            fp_atoms, hedge = self.HGTran_blocks[i](fp_atoms, hedge)

            if (i + 1) % 2 == 0:
                g_x = self.graph_conv(f_atoms, graph)
                f_atoms = g_x + split_2d_squeeze(fp_atoms, a_scope) + f_atoms
            else:
                f_atoms = split_2d_squeeze(fp_atoms, a_scope) + f_atoms
            f_atoms = self.bns[i](f_atoms)
            f_atoms = self.act(f_atoms)
            f_atoms = F.dropout(f_atoms, p=self.dropout, training=is_training)
            layer_x.append(f_atoms)
            layer_e.append(split_2d_squeeze(hedge, hedge_num))
            fp_atoms = pad_atom2d_unsqueeze(f_atoms, nq, a_scope)

        out_atoms = torch.cat(layer_x, dim=-1)
        out_hedge = torch.cat(layer_e, dim=-1)

        out_atoms = self.layer_x(out_atoms)
        out_hedge = self.layer_e(out_hedge)
        return out_atoms, out_hedge


class HGPTranBlock(nn.Module):
    def __init__(self, args: Namespace, node_dim: int = 128, hidden_dim: int = 256, num_heads: int = 8):
        super(HGPTranBlock, self).__init__()
        self.args = args
        self.embedding_dim = node_dim
        self.num_heads = num_heads
        self.alpha = args.model.alpha
        self.hidden_dim = args.gt.hidden_dim

        # key, query, value projections for all heads
        self.q_nodes = nn.Linear(self.embedding_dim, self.num_heads * self.hidden_dim)
        self.k_nodes = nn.Linear(self.embedding_dim, self.num_heads * self.hidden_dim)
        self.v_nodes = nn.Linear(self.embedding_dim, self.num_heads * self.hidden_dim)

        # regularization
        self.node_drop = nn.Dropout(args.model.node_dropout)
        self.edge_drop = nn.Dropout(args.model.edge_dropout)

        self.out_node_layer = nn.Linear(self.hidden_dim, node_dim)
        self.out_edge_layer = nn.Linear(self.hidden_dim, node_dim)

        # build FFN
        self.node_ffn = FFN(in_features=node_dim, hidden_features=hidden_dim, out_features=node_dim,
                            activity=args.model.ffn_act, drop=args.model.node_dropout)
        self.edge_ffn = FFN(in_features=node_dim, hidden_features=hidden_dim, out_features=node_dim,
                            activity=args.model.ffn_act, drop=args.model.edge_dropout)

    def forward(self, node, edge, output_attn=False):
        B, N, D = node.shape
        node_q = self.q_nodes(node).contiguous().view(-1, self.num_heads, self.hidden_dim)
        node_k = self.k_nodes(node).contiguous().view(-1, self.num_heads, self.hidden_dim)
        node_v = self.v_nodes(node).contiguous().view(-1, self.num_heads, self.hidden_dim)

        edge_q = self.q_nodes(edge).contiguous().view(-1, self.num_heads, self.hidden_dim)
        edge_k = self.k_nodes(edge).contiguous().view(-1, self.num_heads, self.hidden_dim)
        edge_v = self.v_nodes(edge).contiguous().view(-1, self.num_heads, self.hidden_dim)

        if output_attn:
            out_node, node_attn = full_attention_conv(node_q, node_k, node_v, output_attn)
            out_edge, edge_attn = full_attention_conv(edge_q, edge_k, edge_v, output_attn)
        else:
            out_node = full_attention_conv(node_q, node_k, node_v)
            out_edge = full_attention_conv(edge_q, edge_k, edge_v)
        out_node = out_node.mean(dim=1)
        out_edge = out_edge.mean(dim=1)

        out_node = self.out_node_layer(self.node_drop(out_node))
        out_edge = self.out_edge_layer(self.edge_drop(out_edge))
        out_node = out_node.contiguous().view(B, -1, D)
        out_edge = out_edge.contiguous().view(B, -1, D)

        out_node = (1 - self.alpha) * out_node + self.alpha * node + self.node_ffn(out_node)
        out_edge = (1 - self.alpha) * out_edge + self.alpha * edge + self.edge_ffn(out_edge)

        return out_node, out_edge


def full_attention_conv(qs, ks, vs, output_attn=False):
    # normalize input
    qs = qs / torch.norm(qs, p=2)  # [N, H, M]
    ks = ks / torch.norm(ks, p=2)  # [L, H, M]
    N = qs.shape[0]

    # numerator
    kvs = torch.einsum("lhm,lhd->hmd", ks, vs)
    attention_num = torch.einsum("nhm,hmd->nhd", qs, kvs)  # [N, H, D]
    attention_num += N * vs

    # denominator
    all_ones = torch.ones([ks.shape[0]]).to(ks.device)
    ks_sum = torch.einsum("lhm,l->hm", ks, all_ones)
    attention_normalizer = torch.einsum("nhm,hm->nh", qs, ks_sum)  # [N, H]

    # attentive aggregated results
    attention_normalizer = torch.unsqueeze(
        attention_normalizer, len(attention_normalizer.shape))  # [N, H, 1]
    attention_normalizer += torch.ones_like(attention_normalizer) * N
    attn_output = attention_num / attention_normalizer  # [N, H, D]

    # compute attention for visualization if needed
    if output_attn:
        attention = torch.einsum("nhm,lhm->nlh", qs, ks).mean(dim=-1)   # [N, N]
        normalizer = attention_normalizer.squeeze(dim=-1).mean(dim=-1, keepdims=True)   # [N,1]
        attention = attention / normalizer

    if output_attn:
        return attn_output, attention
    else:
        return attn_output
