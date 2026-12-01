# -*- coding: utf-8 -*-
# @Time     : 2023/11/2 下午2:14
# @Author   : joker
# @Email    : gryshr@163.com
# @File     : utils.py
# @Project  : Molecular_HyperGraph
import os
import math
import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from easydict import EasyDict
from torch.nn.modules.loss import _Loss
from typing import List, Callable, Union
from torch.optim import Adam, Optimizer
from torch.optim.lr_scheduler import _LRScheduler
from sklearn.metrics import (auc, mean_absolute_error, mean_squared_error, precision_recall_curve, r2_score,
                             roc_auc_score, accuracy_score, log_loss)


def makedirs(path: str, isfile: bool = False):
    """
    Creates a directory given a path to either a directory or file.
    """
    if isfile:
        path = os.path.dirname(path)
    if path != '':
        os.makedirs(path, exist_ok=True)


def rmse(pred, truth):
    return nn.functional.mse_loss(pred, truth) ** 0.5


def get_loss_func(args: EasyDict) -> nn.Module:
    """
    Gets the loss function corresponding to a given dataset type.
    """
    if args.dataset.dataset_type == 'classification':
        return nn.BCEWithLogitsLoss(reduction='none')
    elif args.dataset.dataset_type == 'regression':
        if args.dataset.metric == 'mae':
            return nn.L1Loss(reduction='none')
        elif args.dataset.metric == 'rmse':
            return rmse
        else:
            return nn.MSELoss(reduction='none')
    elif args.dataset.dataset_type == 'multiclass':
        return nn.CrossEntropyLoss(reduction='none')

    raise ValueError(f'Dataset Type "{args.dataset.dataset_type}" not supported. ')


def get_metric_func(metric: str) -> Callable[[Union[List[int], List[float]], List[float]], float]:
    """
    Gets the metric function corresponding to a given metric name.
    """
    if metric == 'auc':
        return roc_auc_score
    if metric == 'prc-auc':
        return prc_auc
    if metric == 'rmse':
        return metric_rmse
    if metric == 'mse':
        return mse
    if metric == 'mae':
        return mean_absolute_error
    if metric == 'r2':
        return r2_score
    if metric == 'accuracy':
        return accuracy
    if metric == 'cross_entropy':
        return log_loss

    raise ValueError(f'Dataset Type "{metric}" not supported. ')


def prc_auc(targets: List[int], preds: List[float]) -> float:
    precision, recall, _ = precision_recall_curve(targets, preds)
    return auc(recall, precision)


def metric_rmse(targets: List[float], preds: List[float]) -> float:
    return math.sqrt(mean_squared_error(targets, preds))


def mse(targets: List[float], preds: List[float]) -> float:
    return mean_squared_error(targets, preds)


def accuracy(targets: List[int], preds: List[float], threshold: float = 0.5) -> float:
    if type(preds[0]) == list:      # multiclass
        hard_preds = [p.index(max(p)) for p in preds]
    else:
        hard_preds = [1 if p > threshold else 0 for p in preds]
    return accuracy_score(targets, hard_preds)


def build_optimizer(model: nn.Module, args: EasyDict) -> Optimizer:
    increase = ['prompt_generator']
    no_increase_param = [param for name, param in model.named_parameters() if not any(inc in name for inc in increase)]
    increase_param = [param for name, param in model.named_parameters() if any(inc in name for inc in increase)]
    params = [{'params': no_increase_param, 'lr': args.optim.init_lr, 'weight_decay': 0},
              {'params': increase_param, 'lr': args.optim.init_lr * 5, 'weight_decay': 0}]
    return Adam(params)


def build_lr_scheduler(optimizer: Optimizer, args: EasyDict, total_epochs: List[int] = None) -> _LRScheduler:
    total_epochs = total_epochs or [args.train.epochs] * args.optim.num_lrs
    return NoamLR(
        optimizer=optimizer,
        warmup_epochs=[args.optim.warmup_epochs] * 2,
        total_epochs=total_epochs * 2,
        steps_per_epoch=args.train.train_data_size // args.train.batch_size,
        init_lr=[args.optim.init_lr, args.optim.init_lr * 5],
        max_lr=[args.optim.max_lr, args.optim.max_lr * 5],
        final_lr=[args.optim.final_lr, args.optim.final_lr * 5]
    )


def param_count(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


class NoamLR(_LRScheduler):
    """
    Noam learning rate scheduler with piecewise linear increase and exponential decay.
    """
    def __init__(self,
                 optimizer: Optimizer,
                 warmup_epochs: List[Union[float, int]],
                 total_epochs: List[int],
                 steps_per_epoch: int,
                 init_lr: List[float],
                 max_lr: List[float],
                 final_lr: List[float]):
        assert len(optimizer.param_groups) == len(warmup_epochs) == len(total_epochs) == len(init_lr) == \
               len(max_lr) == len(final_lr)

        self.num_lrs = len(optimizer.param_groups)

        self.optimizer = optimizer
        self.warmup_epochs = np.array(warmup_epochs)
        self.total_epochs = np.array(total_epochs)
        self.steps_per_epoch = steps_per_epoch
        self.init_lr = np.array(init_lr)
        self.max_lr = np.array(max_lr)
        self.final_lr = np.array(final_lr)

        self.current_step = 0
        self.lr = init_lr
        self.warmup_steps = (self.warmup_epochs * self.steps_per_epoch).astype(int)
        self.total_steps = self.total_epochs * self.steps_per_epoch
        self.linear_increment = (self.max_lr - self.init_lr) / self.warmup_steps

        self.exponential_gamma = (self.final_lr / self.max_lr) ** (1 / (self.total_steps - self.warmup_steps))

        super(NoamLR, self).__init__(optimizer)

    def get_lr(self) -> List[float]:
        return list(self.lr)

    def step(self, current_step: int = None):
        if current_step is not None:
            self.current_step = current_step
        else:
            self.current_step += 1

        for i in range(self.num_lrs):
            if self.current_step <= self.warmup_steps[i]:
                self.lr[i] = self.init_lr[i] + self.current_step * self.linear_increment[i]
            elif self.current_step <= self.total_steps[i]:
                self.lr[i] = self.max_lr[i] * (self.exponential_gamma[i] ** (self.current_step - self.warmup_steps[i]))
            else:
                self.lr[i] = self.final_lr[i]

            self.optimizer.param_groups[i]['lr'] = self.lr[i]


def split_2d_squeeze(x, size):
    device = x.device
    xlen, _, xdim = x.shape
    dst_list = []
    for i in range(xlen):
        temp = x[i, :size[i], :].view(-1, xdim)
        dst_list.append(temp)
    dst = torch.cat(dst_list, dim=0)
    dst = dst.to(device)
    return dst


def pad_atom2d_unsqueeze(x, m, num_list):
    x_len, x_dim = x.shape
    new_x = torch.zeros((len(num_list), m, x_dim), dtype=x.dtype, device=x.device)
    item_index = 0
    for i, count in enumerate(num_list):
        new_x[i, :count] = x[item_index:item_index + count]
        item_index += count

    return new_x


def save_checkpoint(path,
                    model,
                    scaler,
                    args):
    state = {
        'args': args,
        'state_dict': model.state_dict(),
        'data_scaler': {
            'means': scaler.means,
            'stds': scaler.stds
        } if scaler is not None else None,
    }
    torch.save(state, path)


def D(p, z, version='simplified'):  # negative cosine similarity
    if version == 'original':
        z = z.detach()  # stop gradient
        p = F.normalize(p, dim=1)  # l2-normalize
        z = F.normalize(z, dim=1)  # l2-normalize
        return -(p * z).sum(dim=1).mean()

    elif version == 'simplified':
        return - F.cosine_similarity(p, z.detach(), dim=-1).mean()
    else:
        raise Exception


def cycle_index(num, shift):
    arr = torch.arange(num) + shift
    arr[-shift:] = torch.arange(shift)
    return arr


def do_CL(X, Y, args):
    if args.train.normalize:
        X = F.normalize(X, dim=-1)
        Y = F.normalize(Y, dim=-1)

    if args.train.CL_similarity_metric == 'InfoNCE_dot_prod':
        criterion = nn.CrossEntropyLoss()
        B = X.size()[0]
        logits = torch.mm(X, Y.transpose(1, 0))  # B*B
        logits = torch.div(logits, args.train.T)
        labels = torch.arange(B).long().to(logits.device)  # B*1

        CL_loss = criterion(logits, labels)
        pred = logits.argmax(dim=1, keepdim=False)
        CL_acc = pred.eq(labels).sum().detach().cpu().item() * 1. / B

    elif args.train.CL_similarity_metric == 'EBM_dot_prod':
        criterion = nn.BCEWithLogitsLoss()
        neg_Y = torch.cat([Y[cycle_index(len(Y), i + 1)]
                           for i in range(args.train.CL_neg_samples)], dim=0)
        neg_X = X.repeat((args.train.CL_neg_samples, 1))

        pred_pos = torch.sum(X * Y, dim=1) / args.train.T
        pred_neg = torch.sum(neg_X * neg_Y, dim=1) / args.train.T

        loss_pos = criterion(pred_pos, torch.ones(len(pred_pos)).to(pred_pos.device))
        loss_neg = criterion(pred_neg, torch.zeros(len(pred_neg)).to(pred_neg.device))
        CL_loss = loss_pos + args.train.CL_neg_samples * loss_neg

        CL_acc = (torch.sum(pred_pos > 0).float() +
                  torch.sum(pred_neg < 0).float()) / \
                 (len(pred_pos) + len(pred_neg))
        CL_acc = CL_acc.detach().cpu().item()

    else:
        raise Exception

    return CL_loss, CL_acc


def dual_CL(X, Y, args):
    CL_loss_1, CL_acc_1 = do_CL(X, Y, args)
    CL_loss_2, CL_acc_2 = do_CL(Y, X, args)
    return (CL_loss_1 + CL_loss_2) / 2, (CL_acc_1 + CL_acc_2) / 2


def cov_loss(x):
    batch_size, metric_dim = x.size()
    x = x - x.mean(dim=0)
    cov = (x.T @ x) / (batch_size - 1)
    off_diag_cov = cov.flatten()[:-1].view(metric_dim - 1, metric_dim + 1)[:, 1:].flatten()
    return off_diag_cov.pow_(2).sum() / metric_dim


def std_loss(x):
    std = torch.sqrt(x.var(dim=0) + 1e-04)
    return torch.mean(torch.relu(1 - std))


def uniformity_loss(x1, x2, t=2):
    sq_pdist_x1 = torch.pdist(x1, p=2).pow(2)
    uniformity_x1 = sq_pdist_x1.mul(-t).exp().mean().log()
    sq_pdist_x2 = torch.pdist(x2, p=2).pow(2)
    uniformity_x2 = sq_pdist_x2.mul(-t).exp().mean().log()
    return (uniformity_x1 + uniformity_x2) / 2


class NTXentMaximumSimilarity(_Loss):
    """
    Normalized Temperature-scaled Cross Entropy Loss from SimCLR paper.
    """

    def __init__(self, norm: bool = True, tau: float = 0.5, uniformity_reg=0, variance_reg=0, covariance_reg=0):
        super(NTXentMaximumSimilarity, self).__init__()
        self.norm = norm
        self.tau = tau
        self.uniformity_reg = uniformity_reg
        self.variance_reg = variance_reg
        self.covariance_reg = covariance_reg

    def forward(self, z1, z2, **kwargs):
        batch_size, _ = z1.size()
        _, metric_dim = z2.size()
        z1 = z1.view(batch_size, -1, metric_dim)
        z2 = z2.view(batch_size, -1, metric_dim)
        sim_matrix = torch.einsum('ilk,juk->ijlu', z1, z2)

        if self.norm:
            z1_abs = z1.norm(dim=2)
            z2_abs = z2.norm(dim=2)
            sim_matrix = sim_matrix / torch.einsum('il,ju->ijlu', z1_abs, z2_abs)

        sim_matrix = torch.amax(sim_matrix, dim=(2, 3))
        sim_matrix = torch.exp(sim_matrix / self.tau)
        pos_sim = torch.diagonal(sim_matrix)

        loss = pos_sim / (sim_matrix.sum(dim=1) - pos_sim)
        loss = - torch.log(loss).mean()

        if self.variance_reg > 0:
            loss += self.variance_reg * (std_loss(z1) + std_loss(z2))
        if self.covariance_reg > 0:
            loss += self.covariance_reg * (cov_loss(z1) + cov_loss(z2))
        if self.uniformity_reg > 0:
            loss += self.uniformity_reg * uniformity_loss(z1, z2)
        return loss
