# -*- coding: utf-8 -*-
# @Time     : 2023/11/2 下午2:43
# @Author   : joker
# @Email    : gryshr@163.com
# @File     : parsing.py
# @Project  : Molecular_HyperGraph

from argparse import Namespace, ArgumentParser


def parse_train_args() -> Namespace:
    """
    Parses arguments for training (includes modifying/validating arguments).

    :return: A Namespace containing the parsed, modified, and validated args.
    """
    parser = ArgumentParser(description="molecular_hypergraph")
    add_train_args(parser)
    args = parser.parse_args()
    return args


def add_train_args(parser: ArgumentParser):
    """
    Adds training arguments to an ArgumentParser.

    :param parser: An ArgumentParser.
    """
    parser.add_argument('--cfg_file', type=str, default="configs/baselines.yaml", help='path of configurate')
    parser.add_argument('--seed', type=int, default=51, help='overwrite config seed')
