# -*- coding: utf-8 -*-
# @Time     : 2023/11/2 上午9:11
# @Author   : joker
# @Email    : gryshr@163.com
# @File     : features.py
# @Project  : Molecular_HyperGraph
import os
import copy
import torch
import numpy as np
import pickle
import itertools
from pathlib import Path
from argparse import Namespace
from typing import List, Union
from rdkit import Chem
from rdkit.Chem.BRICS import FindBRICSBonds
from rdkit.Chem import ChemicalFeatures
from rdkit.Chem import MACCSkeys
from rdkit import RDConfig

from dhg import Hypergraph, Graph
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')


# Atom feature sizes
MAX_ATOMIC_NUM = 100
ATOM_FEATURES = {
    'atomic_num': list(range(MAX_ATOMIC_NUM)),
    'degree': [0, 1, 2, 3, 4, 5],
    'formal_charge': [-1, -2, 1, 2, 0],
    'chiral_tag': [0, 1, 2, 3],
    'num_Hs': [0, 1, 2, 3, 4],
    'hybridization': [
        Chem.rdchem.HybridizationType.SP,
        Chem.rdchem.HybridizationType.SP2,
        Chem.rdchem.HybridizationType.SP3,
        Chem.rdchem.HybridizationType.SP3D,
        Chem.rdchem.HybridizationType.SP3D2
    ],
}

# len(choices) + 1 to include room for uncommon values; + 2 at end for IsAromatic and mass
ATOM_FDIM = sum(len(choices) + 1 for choices in ATOM_FEATURES.values()) + 2
BOND_FDIM = 14

cur_path = Path.cwd()
parent_path = cur_path.parent
data_path = parent_path.joinpath('data')

# load functional groups embedding
fg2emb = pickle.load(open(data_path.joinpath('fg2emb.pkl'), 'rb'))

# load the smiles of functional groups
smart = []
smart2name = dict()
with open(data_path.joinpath('funcgroup.txt'), "r") as f:
    funcgroups = f.read().strip().split('\n')
    name = [i.split()[0] for i in funcgroups]
    smart = [Chem.MolFromSmarts(i.split()[1]) for i in funcgroups]
    smart2name = dict(zip(smart, name))


def get_atom_fdim() -> int:
    """Gets the dimensionality of atom features."""
    return ATOM_FDIM


def get_bond_fdim() -> int:
    """Gets the dimensionality of bond features."""
    return BOND_FDIM


def onek_encoding_unk(value: int, choices: List[int]) -> List[int]:
    """Creates a one-hot encoding."""
    encoding = [0] * (len(choices) + 1)
    index = choices.index(value) if value in choices else -1
    encoding[index] = 1
    return encoding


def atom_features(atom: Chem.rdchem.Atom, functional_groups: List[int] = None) -> List[Union[bool, int, float]]:
    """Builds a feature vector for an atom."""
    features = onek_encoding_unk(atom.GetAtomicNum() - 1, ATOM_FEATURES['atomic_num']) + \
               onek_encoding_unk(atom.GetTotalDegree(), ATOM_FEATURES['degree']) + \
               onek_encoding_unk(atom.GetFormalCharge(), ATOM_FEATURES['formal_charge']) + \
               onek_encoding_unk(int(atom.GetChiralTag()), ATOM_FEATURES['chiral_tag']) + \
               onek_encoding_unk(int(atom.GetTotalNumHs()), ATOM_FEATURES['num_Hs']) + \
               onek_encoding_unk(int(atom.GetHybridization()), ATOM_FEATURES['hybridization']) + \
               [1 if atom.GetIsAromatic() else 0] + \
               [atom.GetMass() * 0.01]
    if functional_groups is not None:
        features += functional_groups
    return features


def bond_features(bond: Chem.rdchem.Bond) -> List[Union[bool, int, float]]:
    """Builds a feature vector for a bond."""
    if bond is None:
        fbond = [1] + [0] * (BOND_FDIM - 1)
    else:
        bt = bond.GetBondType()
        fbond = [
            0,  # bond is not None
            bt == Chem.rdchem.BondType.SINGLE,
            bt == Chem.rdchem.BondType.DOUBLE,
            bt == Chem.rdchem.BondType.TRIPLE,
            bt == Chem.rdchem.BondType.AROMATIC,
            (bond.GetIsConjugated() if bt is not None else 0),
            (bond.IsInRing() if bt is not None else 0)
        ]
        fbond += onek_encoding_unk(int(bond.GetStereo()), list(range(6)))
    return fbond


def match_fg(mol):
    """Match the functional groups of molecular."""
    fg_emb = []
    for sm in smart:
        if mol.HasSubstructMatch(sm):
            fg_emb.append(fg2emb[smart2name[sm]].tolist())

    if len(fg_emb) == 0:
        fg_emb = [[0] * 133]
    return fg_emb


def getFragmentFeats(mol):
    break_bonds = [mol.GetBondBetweenAtoms(i[0][0], i[0][1]).GetIdx() for i in FindBRICSBonds(mol)]
    if not break_bonds:
        tmp = mol
    else:
        tmp = Chem.FragmentOnBonds(mol, break_bonds, addDummies=False)
    frags_idx_lst = Chem.GetMolFrags(tmp)
    result_ap = []
    result_p = []
    pharm_id = 0
    for frag_idx in frags_idx_lst:
        for atom_id in frag_idx:
            result_ap.append([atom_id, pharm_id])
        try:
            mol_pharm = Chem.MolFromSmiles(Chem.MolFragmentToSmiles(mol, frag_idx))
            emb_0 = maccskeys_emb(mol_pharm)
            emb_1 = pharm_property_types_feats(mol_pharm)
        except Exception:
            emb_0 = [0] * 167
            emb_1 = [0] * 27

        result_p.append(emb_0 + emb_1)

        pharm_id += 1
    return result_ap, result_p


fdefName = os.path.join(RDConfig.RDDataDir, 'BaseFeatures.fdef')
factory = ChemicalFeatures.BuildFeatureFactory(fdefName)


def pharm_property_types_feats(mol, factory=factory):
    types = [i.split('.')[1] for i in factory.GetFeatureDefs().keys()]
    feats = [i.GetType() for i in factory.GetFeaturesForMol(mol)]
    result = [0] * len(types)
    for i in range(len(types)):
        if types[i] in list(set(feats)):
            result[i] = 1
    return result


def maccskeys_emb(mol):
    return list(MACCSkeys.GenMACCSKeys(mol))


class MolGraph:
    """A MolGraph represents the graph structure and featurization of a single molecule."""

    def __init__(self, args, smiles: str, mol) -> None:
        self.args = args
        self.smiles = smiles
        self.n_atoms = 0
        self.n_bonds = 0
        self.f_atoms = []
        self.f_bonds = []
        self.z = []

        self.b2a = []
        self.b2revb = []
        self.bonds = []

        self.f_fgs = match_fg(mol)
        self.n_fgs = len(self.f_fgs)

        self.fragment_ap, self.f_fragment = getFragmentFeats(mol)
        assert len(self.fragment_ap) > 0, "fragment is null"
        if len(self.f_fragment) == 0:
            print("fragment:", len(self.f_fragment), self.fragment_ap)

        if args.train.use_geometric:
            self.coords = mol.GetConformer().GetPositions()
        else:
            self.coords = None

        self.n_atoms = mol.GetNumAtoms()

        # Get atom features
        for _, atom in enumerate(mol.GetAtoms()):
            self.f_atoms.append(atom_features(atom))
            self.z.append(atom.GetAtomicNum())

        # Get bond features
        for a1 in range(self.n_atoms):
            for a2 in range(a1 + 1, self.n_atoms):
                bond = mol.GetBondBetweenAtoms(a1, a2)
                if bond is None:
                    continue
                f_bond = bond_features(bond=bond)

                self.f_bonds.append(self.f_atoms[a1] + f_bond)
                self.f_bonds.append(self.f_atoms[a2] + f_bond)

                b1 = self.n_bonds
                b2 = b1 + 1
                self.b2a.append(a1)
                self.b2a.append(a2)
                self.b2revb.append(b2)
                self.b2revb.append(b1)
                self.n_bonds += 2
                self.bonds.append(np.array([a1, a2]))


class BatchMolGraph:
    """A BatchMolGraph represents the graph structure and featurization of a batch of molecules."""

    def __init__(self, mol_graphs, args: Namespace):
        if args.gpu:
            self.device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        else:
            self.device = torch.device("cpu")

        self.args = args
        self.atom_fdim = get_atom_fdim()
        self.bond_fdim = get_bond_fdim() + self.atom_fdim

        self.n_atoms = 0
        self.n_bonds = 0
        self.n_fgs = 0
        self.atom_num = []
        self.fg_num = []
        self.a_scope = []
        self.b_scope = []
        self.fg_scope = []
        self.frag_scope = []

        f_atoms, f_bonds, f_fgs, z, pos, f_fragment, fragment_ap, *graph_data = self.build_data(mol_graphs)
        hedge_group, hedge_atoms_features, hedge_bonds_features, hedge_num, bonds, hedge_indices = graph_data

        max_node_num = max([atom.shape[0] for atom in f_atoms])

        temp_hedge = [len(heg) for heg in hedge_group]
        self.max_hedge_list_num = max(temp_hedge) if max(temp_hedge) > max_node_num else max_node_num

        self.f_atoms = torch.cat(f_atoms, dim=0)
        self.f_bonds = torch.cat(f_bonds, dim=0)
        self.f_fgs = torch.cat(f_fgs, dim=0)

        if self.args.train.use_geometric:
            self.z = z
            self.pos = torch.cat(pos, dim=0)
        else:
            self.z = None
            self.pos = None
        self.fragment_ap = fragment_ap
        self.f_fragment = torch.cat(f_fragment, dim=0)

        # build the graph and hypergraph
        self.graph_bonds = copy.deepcopy(bonds)
        self.mol_graph = Graph(self.n_atoms, self.graph_bonds)
        self.mol_hyper_graph = Hypergraph.from_graph_kHop(self.mol_graph, 1)

        f_hedge_atoms_list = []
        hg_hedge_atom_indices = []
        hedge_atoms_indices = []
        last_hedge = 0
        for num_mol, mol_a in enumerate(hedge_atoms_features):
            for num_edge, edge_a in enumerate(mol_a):
                hg_hedge_atom_indices.append(num_mol)
                for node in edge_a:
                    f_hedge_atoms_list.append(node)
                    hedge_atoms_indices.append(num_edge + last_hedge)
            last_hedge += len(mol_a)

        f_hedge_bonds_list = []
        hg_hedge_bonds_indices = []
        hedge_bonds_indices = []
        last_hedge = 0
        for num_mol, mol_b in enumerate(hedge_bonds_features):
            for num_edge, edge_b in enumerate(mol_b):
                hg_hedge_bonds_indices.append(num_mol)
                for e in edge_b:
                    f_hedge_bonds_list.append(e)
                    hedge_bonds_indices.append(num_edge + last_hedge)
            last_hedge += len(mol_b)

        self.hedge_num_scope = [item for sublist in [[i] * item for i, item in enumerate(hedge_num[1])] for item in sublist]
        self.hedge_num = hedge_num

        self.hedge_atoms_features = torch.FloatTensor(f_hedge_atoms_list)
        self.hedge_bonds_features = torch.FloatTensor(f_hedge_bonds_list)
        self.hg_hedge_atoms_indices = torch.tensor(hg_hedge_atom_indices)
        self.hg_hedge_bonds_indices = torch.tensor(hg_hedge_bonds_indices)
        self.hedge_atoms_scope = torch.tensor(hedge_atoms_indices)
        self.hedge_bonds_scope = torch.tensor(hedge_bonds_indices)

        self.hedge_bonds_indices = [item for sublist in hedge_indices for subsublist in sublist for item in subsublist]

    def get_components(self):
        return (self.f_atoms.to(self.device), self.f_bonds.to(self.device), self.f_fgs.to(self.device),
                self.atom_num, self.fg_num)

    def get_graph(self):
        return self.mol_graph.to(self.device), self.mol_hyper_graph.to(self.device)

    def get_hyperedge_feature(self):
        return (self.hedge_atoms_features.to(self.device), self.hedge_bonds_features.to(self.device),
                self.hg_hedge_atoms_indices.to(self.device), self.hg_hedge_bonds_indices.to(self.device),
                self.hedge_atoms_scope.to(self.device), self.hedge_bonds_scope.to(self.device),
                self.hedge_num_scope, self.hedge_num)

    def get_graph_bonds(self):
        return self.graph_bonds, self.hedge_bonds_indices

    def generate_hedge_features(self, f_atoms, f_bonds, hedge_group, edge_list):
        hedge_atoms_feature = [[f_atoms[atom] for atom in atoms] for atoms in hedge_group]
        edge_tuple = [list(itertools.permutations(atoms, 2)) for atoms in hedge_group]
        edge_indices = [[edge_list.index(list(pair)) for pair in bond if list(pair) in edge_list] for bond in edge_tuple]
        hedge_bonds_feature = [[f_bonds[index] for index in e_index] for e_index in edge_indices]
        return hedge_atoms_feature, hedge_bonds_feature, edge_indices

    def get_scope(self):
        return (torch.tensor(self.a_scope).to(self.device), torch.tensor(self.b_scope).to(self.device),
                torch.tensor(self.fg_scope).to(self.device), torch.tensor(self.frag_scope).to(self.device))

    def get_geometric_data(self):
        if self.args.train.use_geometric:
            return (torch.tensor(self.z).to(self.device), self.pos.to(dtype=torch.float32, device=self.device),
                    torch.tensor(self.fragment_ap).to(self.device), self.f_fragment.to(self.device))
        else:
            return self.z, self.pos, torch.tensor(self.fragment_ap).to(self.device), self.f_fragment.to(self.device)

    def build_data(self, mol_graphs):
        f_atoms = []
        f_bonds = []
        f_fgs = []
        b2a = []
        b2revb = []
        bonds = []
        z = []
        pos = []
        fragment_ap = []
        f_fragment = []
        hedge_bonds_indices = []

        hedge_group = []
        hedge_atoms_features = []
        hedge_bonds_features = []
        hedge_num = []
        hedge_num_org = []
        last_num_bonds = 0
        frag_num = 0
        frag_a_scope = []
        index = 0
        for i, mol_graph in enumerate(mol_graphs):
            edge_list = []

            for b in range(mol_graph.n_bonds):
                b2a.append(self.n_atoms + mol_graph.b2a[b])
                b2revb.append(self.n_bonds + mol_graph.b2revb[b])
                bonds.append([b2a[-1], self.n_atoms + mol_graph.b2a[mol_graph.b2revb[b]]])
                edge_list.append([mol_graph.b2a[b], mol_graph.b2a[mol_graph.b2revb[b]]])

            assert len(mol_graph.f_bonds) == len(edge_list), \
                (f"the f_bonds len is {len(mol_graph.f_bonds)}, the bond len is {len(mol_graph.bonds)} "
                 f"the n_bonds is {mol_graph.n_bonds} the bonds len is {len(edge_list)}  {edge_list}")

            self.a_scope.extend([i] * mol_graph.n_atoms)
            self.b_scope.extend([i] * mol_graph.n_bonds)
            self.fg_scope.extend([i] * mol_graph.n_fgs)
            self.atom_num.append(mol_graph.n_atoms)
            self.fg_num.append(mol_graph.n_fgs)
            self.n_atoms += mol_graph.n_atoms
            self.n_bonds += mol_graph.n_bonds
            self.n_fgs += mol_graph.n_fgs

            graph = Graph(mol_graph.n_atoms, mol_graph.bonds)
            hypergraph = Hypergraph.from_graph_kHop(graph, 1)
            hedge_num_org.append(hypergraph.num_e)

            hedge = [i for i in hypergraph.e[0] if len(i) > 1]
            hedge_group.append(hedge)
            hedge_num.append(len(hedge))

            hedge_atom_features, hedge_bond_features, hedge_indices = self.generate_hedge_features(
                mol_graph.f_atoms, mol_graph.f_bonds, hedge, edge_list)

            if len(hedge_atom_features) < hypergraph.num_e:
                temp_a = [0] * get_atom_fdim()
                temp_b = [0] * (get_bond_fdim() + get_atom_fdim())
                temp_a_list = [temp_a, temp_a]
                temp_b_list = [temp_b, temp_b]

                for _ in range(hypergraph.num_e - len(hedge_atom_features)):
                    hedge_atom_features.append(temp_a_list)
                    hedge_bond_features.append(temp_b_list)

            hedge_atoms_features.append(hedge_atom_features)
            hedge_bonds_features.append(hedge_bond_features)
            hedge_indices = [[bonds[item + last_num_bonds] for item in indices] for indices in hedge_indices]
            hedge_bonds_indices.append(hedge_indices)

            last_num_bonds = len(bonds)
            self.frag_scope.extend([index] * len(mol_graph.f_fragment))

            if self.args.train.use_geometric:
                z.extend(mol_graph.z)
                pos.append(torch.tensor(mol_graph.coords))

            fragment_ap.append(mol_graph.fragment_ap)
            f_fragment.append(torch.tensor(mol_graph.f_fragment))

            f_atoms.append(torch.FloatTensor(mol_graph.f_atoms))
            f_bonds.append(torch.FloatTensor(mol_graph.f_bonds))
            f_fgs.append(torch.FloatTensor(mol_graph.f_fgs))

            mol_graph.fragment_ap.sort(key=lambda x: x[0])
            for k, v in mol_graph.fragment_ap:
                frag_a_scope.extend([v + frag_num])

            frag_num += max([v for k, v in mol_graph.fragment_ap]) + 1
            index += 1

        return (f_atoms, f_bonds, f_fgs, z, pos, f_fragment, frag_a_scope, hedge_group,
                hedge_atoms_features, hedge_bonds_features, [hedge_num_org, hedge_num], bonds, hedge_bonds_indices)


def mol2graph(smiles_batch: List[str], mols_batch: List, args: Namespace) -> BatchMolGraph:
    """Converts a list of SMILES strings to a BatchMolGraph."""
    mol_graphs = [MolGraph(args, smiles_batch[i], mols_batch[i]) for i in range(len(smiles_batch))]
    return BatchMolGraph(mol_graphs, args)
