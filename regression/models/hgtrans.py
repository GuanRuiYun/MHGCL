# -*- coding: utf-8 -*-
# @Time     : 2024/1/24 下午4:51
# @Author   : joker
# @Email    : gryshr@163.com
# @File     : hgtrans.py
# @Project  : Molecular_HyperGraph
from argparse import Namespace
import torch
import numpy as np
import torch.nn as nn
from .layers import LearnableCoefficient


class HGPropagationLayers(nn.Module):
    def __init__(self, args: Namespace):
        super(HGPropagationLayers, self).__init__()
        self.args = args
        self.emb_dim = args.model.emb_dim
        self.num_head = args.model.num_heads

        assert self.emb_dim % self.num_head == 0

        self.d_k = self.emb_dim // self.num_head
        self.d_v = self.emb_dim // self.num_head

        self.scaling = self.d_k ** -0.5

        # stage layers
        self.ciim = CIIBlock(args)
        self.aiim = AIIBlock(args)

        # Learnable Coefficients
        self.coef1 = LearnableCoefficient()
        self.coef2 = LearnableCoefficient()

        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.001)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x, edge):
        B, D = x.shape

        nodes_q = x.contiguous().view(B, self.num_head, self.d_k)
        nodes_q = nodes_q * self.scaling

        nodes_k = x.contiguous().view(B, self.d_k, self.num_head)
        nodes_v = x.contiguous().view(B, self.num_head, self.d_v)

        edge_k = edge.contiguous().view(B, self.d_k, self.num_head)
        edge_v = edge.contiguous().view(B, self.num_head, self.d_v)

        # stage
        stage1_q = self.ciim(nodes_q, edge_k, edge_v)
        stage2_q = self.ciim(stage1_q.contiguous().view(B, self.num_head, self.d_k), nodes_k, nodes_v)
        stage3_q = self.aiim(stage2_q.contiguous().view(B, self.num_head, self.d_k), edge_k, edge_v)
        # out merge
        out_q = self.coef1(stage1_q) + self.coef2(stage2_q) + stage3_q

        return out_q


class CIIBlock(nn.Module):
    def __init__(self, args: Namespace):
        super(CIIBlock, self).__init__()
        self.args = args
        self.emb_dim = args.model.emb_dim
        self.node_dropout = args.model.node_dropout
        self.h = args.model.num_heads
        self.d_k = self.emb_dim // self.h
        self.d_v = self.emb_dim // self.h

        # regularization
        self.attn_drop = nn.Dropout(self.node_dropout)

        # Learnable Coefficients
        self.coef1 = LearnableCoefficient()
        self.coef2 = LearnableCoefficient()

        self.out_v = nn.Linear(self.h * self.d_v, self.emb_dim)
        self.norm = nn.LayerNorm(self.emb_dim)
        self.out_q = nn.Linear(self.emb_dim, self.emb_dim)

    def forward(self, q, k, v):
        B = q.shape[0]
        c_att = torch.matmul(q, k) / np.sqrt(self.d_k)
        c_att = torch.softmax(c_att, dim=-1)
        c_att = self.attn_drop(c_att)

        v_att = torch.matmul(c_att, v) + self.coef1(v)

        v_att = v_att.contiguous().view(B, self.h * self.d_v)
        f_q = q.contiguous().view(B, self.h * self.d_v)

        out_q = self.out_q(self.norm(self.coef2(f_q) + self.out_v(v_att)))

        return out_q


class AIIBlock(nn.Module):
    def __init__(self, args: Namespace):
        super(AIIBlock, self).__init__()
        self.args = args
        self.emb_dim = args.model.emb_dim
        self.node_dropout = args.model.node_dropout
        self.h = args.model.num_heads
        self.d_k = self.emb_dim // self.h
        self.d_v = self.emb_dim // self.h

        # regularization
        self.attn_drop = nn.Dropout(self.node_dropout)

        # Learnable Coefficients
        self.coef1 = LearnableCoefficient()

        self.out_v = nn.Linear(self.h * self.d_v, self.emb_dim)
        self.norm = nn.LayerNorm(self.emb_dim)
        self.out_q = nn.Linear(self.emb_dim, self.emb_dim)

    def forward(self, q, k, v):
        B = q.shape[0]
        a_att = torch.matmul(q, k) / np.sqrt(self.d_k)
        a_att = torch.softmax(a_att, dim=-1)
        a_att = self.attn_drop(a_att)

        v_att = torch.matmul(a_att, v).contiguous().view(B, self.h * self.d_v)

        f_q = q.contiguous().view(B, self.h * self.d_v)
        out_q = self.out_q(self.norm(self.coef1(f_q) + self.out_v(v_att)))

        return out_q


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
