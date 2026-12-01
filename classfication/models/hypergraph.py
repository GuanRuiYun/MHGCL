# -*- coding: utf-8 -*-
# @Time     : 2024/3/14 下午4:41
# @Author   : joker
# @Email    : gryshr@163.com
# @File     : hypergraph.py
# @Project  : Molecular_HyperGraph
from argparse import Namespace
import torch
import torch.nn as nn
from torch_scatter import scatter
from dhg.nn import UniGCNConv, GCNConv, UniGATConv
from torch_geometric.nn import global_max_pool as gmp
from utils import NTXentMaximumSimilarity
from .hgtrans import HGPropagationLayers
from .geoattn import Geometric
from .layers import LearnableWeights, act_class_mapping
from .equivariant import EquivariantScalar
from .hgptrans import HGeoPTrans, HGPTrans


class Hypergraph(nn.Module):
    """
        branch twos: nodes and functions grouped
        use Hypergraph convolution and attention
    """
    def __init__(self, args: Namespace, input_dim: int, output_dim: int):
        super(Hypergraph, self).__init__()
        self.args = args
        self.task_type = args.train.task_type
        self.num_tasks = args.model.output_size
        self.hidden_dim = args.model.hidden_dim
        self.node_dim = input_dim

        if self.args.model.conv == "HGCN":
            self.conv1 = UniGCNConv(input_dim, output_dim)
            self.conv2 = UniGATConv(output_dim, input_dim)
        elif self.args.model.conv == "GCN":
            self.conv1 = GCNConv(input_dim, output_dim)
            self.conv2 = GCNConv(output_dim, input_dim)
        self.act = act_class_mapping[args.model.mlp_act.lower()]()

        self.input_norm = nn.LayerNorm(input_dim, eps=1e-6)

        # embedding the fg and the fragment
        self.pharm_layer = nn.Linear(2 * input_dim, input_dim)

        self.direction = 1
        self.gru = nn.GRU(self.node_dim, self.node_dim, batch_first=True, bidirectional=False)

        self.propagate_coef = LearnableWeights()

        if self.args.train.use_geometric:
            self.geo_layer = Geometric(args)
            self.HGTran = HGeoPTrans(args)
            self.Tran = HGPTrans(args)
            self.propagate = HGPropagationLayers(args)
            mean = torch.scalar_tensor(0)
            self.register_buffer("mean", mean)
            std = torch.scalar_tensor(1)
            self.register_buffer("std", std)
            self.max_sim_loss = NTXentMaximumSimilarity()
            self.equivariant = EquivariantScalar(input_dim, args.model.act)
        else:
            self.geo_layer = None
            self.HGTran = HGPTrans(args)
            self.ae_norm = nn.BatchNorm1d(self.node_dim)
            self.out_node = nn.Sequential(nn.Linear(input_dim * 2, self.hidden_dim * 2),
                                          nn.BatchNorm1d(self.hidden_dim * 2),
                                          self.act,
                                          nn.Linear(self.hidden_dim * 2, self.hidden_dim),
                                          nn.BatchNorm1d(self.hidden_dim),
                                          self.act,
                                          nn.Linear(self.hidden_dim, self.node_dim)
                                          )

        self.out_frag = nn.Sequential(nn.Linear(input_dim, self.hidden_dim),
                                      nn.BatchNorm1d(self.hidden_dim),
                                      self.act,
                                      nn.Linear(self.hidden_dim, self.hidden_dim),
                                      nn.BatchNorm1d(self.hidden_dim),
                                      self.act,
                                      nn.Linear(self.hidden_dim, self.num_tasks),
                                      nn.BatchNorm1d(self.num_tasks)
                                      )

    def forward(self, feature, graph, indices, geometric, is_train):
        f_atoms, f_fgs, fp_atoms, fp_hedge_embs = feature
        G, HG = graph
        a_scope, fg_scope, hedge_bonds_indices, atom_num, hedge_num = indices
        z, pos, fragment_ap, f_fragment, frag_scope = geometric

        g_fgs = scatter(f_fgs, fg_scope, dim=0, reduce='max') + scatter(f_fgs, fg_scope, dim=0, reduce='mean')
        g_frags = scatter(f_fragment, frag_scope, dim=0, reduce='max') + scatter(f_fragment, frag_scope, dim=0, reduce='mean')

        pharm = torch.cat((g_fgs, g_frags), dim=-1)
        pharm = self.pharm_layer(pharm)

        if self.args.model.conv == "HGCN":
            conv_g = HG
        elif self.args.model.conv == "GCN":
            conv_g = G

        # Calc the data of coarse
        g_node = self.conv1(f_atoms, conv_g)  # (num_node * D)
        g_node = self.act(g_node)  # (num_node * D)
        g_node = self.conv2(g_node, conv_g)
        g_node = self.input_norm(g_node + f_atoms)

        f_node = f_atoms
        scope = [atom_num, hedge_num]
        if self.args.train.use_geometric:
            # 3D for node, 2D for graph
            geo_data = self.geo_layer(geometric, f_node, a_scope, hedge_bonds_indices)
            g_x, vec = self.HGTran(f_atoms, fp_atoms, conv_g, fp_hedge_embs, scope, geo_data, hedge_bonds_indices, is_train)
            g_x = self.propagate_coef(g_x, f_node)

            geo_x = self.equivariant.pre_reduce(g_x, vec, z, pos, fragment_ap)  # geo_x: [N]
            geo_x = geo_x * self.std
            geo_x = self.equivariant.post_reduce(geo_x)
            geo_x = geo_x + self.mean

            h_x, h_edge = self.Tran(f_atoms, fp_atoms, conv_g, fp_hedge_embs, scope, is_train)
            h_x = h_x + g_node
            h_x = self.propagate_coef(h_x, f_node)
            e2v_a = conv_g.e2v(h_edge)
            x = self.propagate(geo_x, h_x)
            max_loss = self.max_sim_loss(geo_x, h_x)
            h_x = h_x + e2v_a
            # 2D & 3D generate the fragment
            g_frag_x = scatter(geo_x, fragment_ap, dim=0, reduce='max')
            frag_x = scatter(h_x, fragment_ap, dim=0, reduce='max')
            frag_x = frag_x + f_fragment + g_frag_x
            hidden = frag_x.unsqueeze(1).max(1)[0].unsqueeze(0).repeat(self.direction, 1, 1)
            frag_out_x, hidden = self.gru(frag_x.unsqueeze(1), hidden)
            frag_out_x = frag_out_x.squeeze(1)

            frag_out = gmp(frag_out_x, frag_scope)
            # fusion
            geo_out = scatter(geo_x, a_scope, dim=0, reduce='max')
            h_out = scatter(h_x, a_scope, dim=0, reduce='max')
            x = scatter(x, a_scope, dim=0, reduce='sum')
            out = geo_out + h_out + frag_out + pharm + x
            out = self.out_frag(out)

            return [h_x, e2v_a, f_node, max_loss, out]
        else:
            h_x, h_edge = self.HGTran(f_atoms, fp_atoms, conv_g, fp_hedge_embs, scope, is_train)
            h_x = h_x + g_node
            h_x = self.propagate_coef(h_x, f_node)
            e2v_a = conv_g.e2v(h_edge)

            he_x = h_x + e2v_a
            he_x = self.ae_norm(he_x)

            frag_x = scatter(he_x, fragment_ap, dim=0, reduce='max')
            frag_x = frag_x + f_fragment
            hidden = frag_x.unsqueeze(1).max(1)[0].unsqueeze(0).repeat(self.direction, 1, 1)
            frag_out_x, hidden = self.gru(frag_x.unsqueeze(1), hidden)
            frag_out_x = frag_out_x.squeeze(1)

            frag_out = gmp(frag_out_x, frag_scope)

            out_node = torch.cat((he_x, e2v_a), dim=-1)
            out_node = self.out_node(out_node)

            out_node = scatter(out_node, a_scope, dim=0, reduce='max')
            out = out_node + frag_out + pharm

            out = self.out_frag(out)
            return [h_x, e2v_a, f_node, None, out]
