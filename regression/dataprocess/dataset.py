# -*- coding: utf-8 -*-
# @Time     : 2023/11/2 下午6:28
# @Author   : joker
# @Email    : gryshr@163.com
# @File     : dataset.py
# @Project  : Molecular_HyperGraph
import os
import csv
import pickle
from rdkit import Chem
from tqdm import tqdm
from logging import Logger
from easydict import EasyDict
from .data import MoleculeDatapoint, MoleculeDataset, MoleculeQmDatapoint
from typing import Tuple
from .scaffold import scaffold_split
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')


def filter_invalid_smiles(data: MoleculeDataset) -> MoleculeDataset:
    """
    Filters out invalid SMILES.

    :param data: A MoleculeDataset.
    :return: A MoleculeDataset with only valid molecules.
    """
    return MoleculeDataset([datapoint for datapoint in data
                            if datapoint.smiles != '' and datapoint.mol is not None
                            and datapoint.mol.GetNumHeavyAtoms() > 0])


def get_data(path: str,
             skip_invalid_smiles: bool = True,
             args: EasyDict = None,
             max_data_size: int = None,
             logger: Logger = None) -> MoleculeDataset:
    """
    Gets smiles string and target values from a CSV file.
    """
    debug = logger.debug if logger is not None else print
    if args is not None:
        max_data_size = max_data_size if max_data_size is not None else args.dataset.max_data_size

    skip_smiles = set()

    smile_path = os.path.join(path, 'smiles.csv')
    lines = []
    # Load smiles data
    with open(smile_path) as f:
        f.seek(0)
        reader = csv.reader(f, delimiter=',')
        next(reader)
        for line in reader:
            smiles = line[0]
            if smiles in skip_smiles:
                continue

            lines.append(line)
            if len(lines) > max_data_size:
                break
        del reader

    arr_coor = []
    smiles_coor = {}
    if args.train.use_geometric:
        if args.dataset.name in ['bace', 'bbbp', 'clintox', 'esol', 'hiv', 'lipo', 'muv', 'sider', 'tox21']:
            fr_3d_path = os.path.join(path, '3D_coor.txt')
            with open(fr_3d_path, 'r') as f:
                f.seek(0)
                for line in f:
                    arrLin = line.strip().split("\t")
                    if len(arrLin) == 4:
                        arr_coor.append(line.strip())
                    else:
                        smiles_coor[arrLin[0]] = arr_coor
                        arr_coor = []

    data = MoleculeDataset([
        MoleculeDatapoint(
            line=line,
            coor=smiles_coor,
            args=args
        ) for i, line in tqdm(enumerate(lines), total=len(lines)) if Chem.MolFromSmiles(line[0]) is not None
    ])

    # Filter out invalid SMILES
    if skip_invalid_smiles:
        original_data_len = len(data)
        data = filter_invalid_smiles(data)

        if len(data) < original_data_len:
            debug(f'Warning: {original_data_len - len(data)} SMILES are invalid.')

    return data


def split_data(data: MoleculeDataset,
               split_type: str = 'random',
               sizes: Tuple[float, float, float] = (0.8, 0.1, 0.1),
               seed: int = 0,
               args: EasyDict = None,
               logger: Logger = None) -> Tuple[MoleculeDataset, MoleculeDataset, MoleculeDataset]:
    """
    Splits data into training, validation, and test splits.
    """
    assert len(sizes) == 3 and sum(sizes) == 1, 'sizes invalid for split'

    if split_type == 'scaffold_balanced':
        return scaffold_split(data, sizes=sizes, balanced=True, seed=seed,
                              logger=logger)
    elif split_type == 'random':
        data.shuffle(seed=seed)

        train_size = int(sizes[0] * len(data))
        train_val_size = int((sizes[0] + sizes[1]) * len(data))
        train = data[: train_size]
        val = data[train_size: train_val_size]
        test = data[train_val_size:]

        return MoleculeDataset(train), MoleculeDataset(val), MoleculeDataset(test)
    else:
        raise ValueError(f'split_type "{split_type}" not supported.')


class Collator:
    def __init__(self):
        super(Collator, self).__init__()

    def __call__(self, data):
        mol_batch = MoleculeDataset(data)
        return mol_batch


def load_pkl_data(files):
    with open(files, 'rb') as f:
        data = pickle.load(f)

    return data


def get_qm9_data(path: str,
                 skip_invalid_smiles: bool = True,
                 args: EasyDict = None,
                 max_data_size: int = None,
                 logger: Logger = None):
    """
    Loads QM9 dataset from a pickle file.
    """
    debug = logger.debug if logger is not None else print
    if args is not None:
        max_data_size = max_data_size if max_data_size is not None else args.dataset.max_data_size
    qm_data = load_pkl_data(path)

    data = MoleculeDataset([
        MoleculeQmDatapoint(
            line[2], line[1], line[3]
        ) for i, line in tqdm(enumerate(qm_data), total=len(qm_data))
        if line[1].GetConformer(0).GetPositions() is not None
    ])

    # Filter out invalid SMILES
    if skip_invalid_smiles:
        original_data_len = len(data)
        data = filter_invalid_smiles(data)

        if len(data) < original_data_len:
            debug(f'Warning: {original_data_len - len(data)} SMILES are invalid.')

    return data
