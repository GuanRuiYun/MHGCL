# -*- coding: utf-8 -*-
# @Time     : 2023/12/12 上午10:14
# @Author   : joker
# @Email    : gryshr@163.com
# @File     : model.py
# @Project  : Molecular_HyperGraph
from argparse import Namespace
import torch
import torch.nn as nn
from easydict import EasyDict
from dataprocess.features import mol2graph
from .layers import HEdgeAggregation
from torch_geometric.nn import global_max_pool as gmp
from utils import pad_atom2d_unsqueeze
from .hypergraph import Hypergraph


def build_model(args: EasyDict) -> nn.Module:
    """
    Builds a Molecular Dual-Pathway Model for Molecular property predict, which is a hypergraph neural network
    and transformers. The hypergraph neural network capture the local pathway, the transformer capture the global pathway.
    :param args:
    :return:
    """
    args.model.output_size = args.model.num_tasks
    model = MolGraphModel(args)
    return model


class MolGraphModel(nn.Module):
    """
        Molecule hypergraph transformer model
    """

    def __init__(self, args: Namespace):
        super(MolGraphModel, self).__init__()
        self.args = args.model
        self.hidden_dim = args.model.hidden_dim
        self.num_layers = args.model.num_layers
        self.output_size = args.model.output_size
        self.dataset_type = args.dataset.dataset_type
        self.atom_fdim = args.fatom_dim
        self.bond_fdim = args.fbond_dim + self.atom_fdim
        self.hedge_fdim = self.bond_fdim
        self.fg_fdim = self.atom_fdim
        self.embedding_dim = args.model.emb_dim

        # encode data: atom, bonds, functional group and hyperedge
        self.embedding = MoleculeEmbedding(args, self.atom_fdim, self.bond_fdim, self.fg_fdim)

        # build hypergraph
        self.HGStruct = Hypergraph(args, args.model.emb_dim, args.model.hidden_dim)

    def forward(self, batch, is_training=False):
        feature, graph, indices, geometric = self.embedding(batch)
        out = self.HGStruct(feature, graph, indices, geometric, is_training)
        return out


class MoleculeEmbedding(nn.Module):
    def __init__(self,
                 args: Namespace,
                 atom_dim: int = None,
                 bond_dim: int = None,
                 fg_dim: int = None):
        super(MoleculeEmbedding, self).__init__()
        self.args = args
        self.atom_dim = atom_dim
        self.bond_dim = bond_dim
        self.fg_dim = fg_dim
        self.batch = args.train.batch_size
        self.nmp_layers = args.model.num_layers
        self.embedding_dim = args.model.emb_dim
        self.hidden_dim = args.model.hidden_dim
        self.edge_types = args.gt.edge_type

        if args.gpu:
            self.device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        else:
            self.device = torch.device("cpu")

        # function groups embedding
        self.fg_emb = nn.Linear(self.fg_dim, self.embedding_dim)
        # hedge atoms feature embedding
        self.a_emb = nn.Linear(self.atom_dim, self.embedding_dim)
        # hedge bonds feature embedding
        self.b_emb = nn.Linear(self.bond_dim, self.embedding_dim)

        self.frag_emb = nn.Linear(args.model.frag_dim, self.embedding_dim)

        self.hedge_agg = HEdgeAggregation(input_dim=self.embedding_dim, output_dim=self.hidden_dim,
                                          activation=args.model.mlp_act, edge_types=self.edge_types)

        if self.args.train.use_geometric:
            self.z_embedding = nn.Embedding(100, args.model.emb_dim)
            self.combine = nn.Linear(self.embedding_dim * 3, self.embedding_dim)
        else:
            self.z_embedding = None
            self.combine = None

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.fg_emb.weight)
        self.fg_emb.bias.data.fill_(0.0)
        nn.init.xavier_uniform_(self.a_emb.weight)
        self.a_emb.bias.data.fill_(0.0)
        nn.init.xavier_uniform_(self.b_emb.weight)
        self.b_emb.bias.data.fill_(0.0)
        if self.combine is not None:
            nn.init.xavier_uniform_(self.combine.weight)
            self.combine.bias.data.fill_(0)

    def forward(self, batch):
        smiles, mols = batch
        mol_graph = mol2graph(smiles, mols, args=self.args)
        f_atoms, _, f_fgs, atom_num, fg_num = mol_graph.get_components()
        G, HG = mol_graph.get_graph()
        (hedge_f_atoms, hedge_f_bonds, _, _, hedge_atoms_scope,
         hedge_bonds_scope, _, _) = mol_graph.get_hyperedge_feature()

        a_scope, _, fg_scope, frag_scope = mol_graph.get_scope()
        _, hedge_bonds_indices = mol_graph.get_graph_bonds()
        hedge_bonds_indices = torch.tensor(hedge_bonds_indices).transpose(1, 0).to(self.device)
        z, pos, fragment_ap, f_fragment = mol_graph.get_geometric_data()

        f_atoms_emb = self.a_emb(f_atoms)
        del f_atoms

        # Embedding the functions group
        fgs_emb = self.fg_emb(f_fgs)
        del f_fgs

        hedge_f_atoms = self.a_emb(hedge_f_atoms)
        hedge_fatoms = gmp(hedge_f_atoms, hedge_atoms_scope)

        hedge_f_bonds = self.b_emb(hedge_f_bonds)
        hedge_fbonds = gmp(hedge_f_bonds, hedge_bonds_scope)

        node_features, hedge_features = self.hedge_agg(hedge_fatoms, hedge_fbonds, HG, f_atoms_emb)

        if self.args.train.use_geometric:
            z_emb = torch.tensor(z).to(self.device)
            z_emb = self.z_embedding(z_emb)
            f_atoms_emb = torch.cat((f_atoms_emb, node_features, z_emb), dim=-1)
            f_atoms_emb = self.combine(f_atoms_emb)
        else:
            f_atoms_emb = f_atoms_emb + node_features

        f_fragment = self.frag_emb(f_fragment.float())

        # generate the hyperedge features
        atoms_pad_features = pad_atom2d_unsqueeze(f_atoms_emb, mol_graph.max_hedge_list_num, mol_graph.atom_num)
        hedge_pad_features = pad_atom2d_unsqueeze(hedge_features, mol_graph.max_hedge_list_num, mol_graph.hedge_num[0])

        feat = [f_atoms_emb, fgs_emb, atoms_pad_features, hedge_pad_features]
        scope = [a_scope, fg_scope, hedge_bonds_indices, mol_graph.atom_num, mol_graph.hedge_num[0]]
        geometric = [z, pos, fragment_ap, f_fragment, frag_scope]

        return feat, [G, HG], scope, geometric
