# -*- coding: utf-8 -*-
# @Time     : 2024/6/7 下午2:31
# @Author   : joker
# @Email    : gryshr@163.com
# @File     : equivariant.py
# @Project  : Molecular_HyperGraph
from abc import ABCMeta
import torch
import torch.nn as nn
from .layers import act_class_mapping


class OutputHead(nn.Module, metaclass=ABCMeta):

    def __init__(self, allow_pretrain_model):
        super(OutputHead, self).__init__()
        self.allow_pretrain_model = allow_pretrain_model

    def reset_parameters(self):
        pass

    @staticmethod
    def pre_reduce(self, x, v, z, pos, batch):
        return

    def post_reduce(self, x):
        return x


class GateEquivariantBlock(nn.Module):

    def __init__(self, hidden_dim, out_dim, intermediate_dims=None, act='silu', scalar_act=False):
        super(GateEquivariantBlock, self).__init__()
        self.out_dim = out_dim
        self.hidden_dim = hidden_dim
        if intermediate_dims is None:
            intermediate_dims = hidden_dim

        self.vec1_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.vec2_proj = nn.Linear(hidden_dim, out_dim, bias=False)

        act_class = act_class_mapping[act.lower()]
        self.update_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, intermediate_dims),
            act_class(),
            nn.Linear(intermediate_dims, out_dim * 2)
        )
        self.act = act_class() if scalar_act else None

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.vec1_proj.weight)
        nn.init.xavier_uniform_(self.vec2_proj.weight)
        nn.init.xavier_uniform_(self.update_net[0].weight)
        self.update_net[0].bias.data.fill_(0)
        nn.init.xavier_uniform_(self.update_net[2].weight)
        self.update_net[2].bias.data.fill_(0)

    def forward(self, x, v):
        vec1 = torch.norm(self.vec1_proj(v), dim=-2)
        vec2 = self.vec2_proj(v)

        x = torch.cat([x, vec1], dim=-1)
        x, v = torch.split(self.update_net(x), self.out_dim, dim=-1)

        v = v.unsqueeze(1) * vec2

        if self.act is not None:
            x = self.act(x)
        return x, v


class EquivariantScalar(OutputHead):
    def __init__(self, hidden_dim, activation="silu", allow_pretrain_model=True):
        super(EquivariantScalar, self).__init__(allow_pretrain_model=allow_pretrain_model)
        self.out_net = nn.ModuleList([
            GateEquivariantBlock(
                hidden_dim,
                hidden_dim * 2,
                act=activation,
                scalar_act=True
            ),
            GateEquivariantBlock(
                hidden_dim * 2,
                hidden_dim,
                act=activation,
                scalar_act=False
            )
        ])

    def reset_parameters(self):
        for layer in self.out_net:
            layer.reset_parameters()

    def pre_reduce(self, x, v, z, pos, batch):
        for layer in self.out_net:
            x, v = layer(x, v)
        # include v in output to make sure all parameters have a gradient
        return x + v.sum() * 0
