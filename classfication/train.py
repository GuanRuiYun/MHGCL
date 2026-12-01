# -*- coding: utf-8 -*-
# @Time     : 2023/11/1 下午5:57
# @Author   : joker
# @Email    : gryshr@163.com
# @File     : train.py
# @Project  : Molecular_HyperGraph
import os
import sys
sys.path.append('.')
import yaml
import warnings
import torch
import logging
import random
import numpy as np
from logging import Logger
from time import time
from easydict import EasyDict
from datetime import datetime
warnings.filterwarnings('ignore')
from tqdm import trange, tqdm
from parsing import parse_train_args
from torch.optim.lr_scheduler import ExponentialLR
from torch.utils.data import DataLoader
from utils import (get_loss_func, get_metric_func, build_optimizer, build_lr_scheduler, param_count, NoamLR,
                   makedirs, save_checkpoint, dual_CL, D)
from dataprocess.dataset import get_data, split_data, Collator
from models import build_model
from dataprocess.data import StandardScaler
from dataprocess.features import get_atom_fdim, get_bond_fdim
from evaluate import evaluate, evaluate_predictions, predict


def setup_seed(seed):
    """
    Setup the seed
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    random.seed(seed)
    print(f"random seed: {seed}")


def run_training(data, args: EasyDict, logger: Logger = None):
    setup_seed(args.seed)
    info = logger.info if logger is not None else print
    debug = logger.debug if logger is not None else print

    args.model.num_tasks = data.num_tasks()
    args.dataset.max_data_size = args.dataset.max_node_num = data.get_max_nodes()
    args.model.task_names = args.dataset.name
    info(args)

    log = f'Number of tasks = {args.model.num_tasks}'
    info(log)
    info(f'Geometric = {args.train.use_geometric}, task_type = {args.train.task_type}')

    if args.dataset.metric is None:
        if args.dataset.dataset_type == 'classification':
            args.metric = 'auc'
        elif args.dataset.dataset_type == 'multiclass':
            args.dataset.metric = 'cross_entropy'
        else:
            args.dataset.metric = 'rmse'

    if not ((args.dataset.dataset_type == 'classification' and args.dataset.metric in ['auc', 'prc-auc', 'accuracy']) or
            (args.dataset.dataset_type == 'regression' and args.dataset.metric in ['rmse', 'mae', 'mse', 'r2']) or
            (args.dataset.dataset_type == 'multiclass' and args.dataset.metric in ['cross_entropy', 'accuracy'])):
        raise ValueError(f'Metric "{args.dataset.metric}" invalid for dataset type "{args.dataset.dataset_type}".')

    # minimize score means min score limits
    args.minimize_score = args.dataset.metric in ['rmse', 'mae', 'mse', 'cross_entropy']

    train_data, val_data, test_data = split_data(data=data, split_type=args.dataset.split_type, sizes=args.dataset.split_sizes,
                                                 seed=args.seed, args=args)

    # the arguments use for scheduler
    args.train.train_data_size = len(train_data)

    info(f'Total size = {len(data):,} | '
         f'train size = {len(train_data):,} | val size = {len(val_data):,} | test size = {len(test_data):,}')
    log = f'{args.dataset.name}_{args.dataset.split_type}_{args.dataset.metric}_{args.train.epochs}_{args.model.conv}_{str(int(time()))}.\r\n'
    info(log)

    log = f'Total size = {len(data):,} | train size = {len(train_data):,} | val size = {len(val_data):,} | test size = {len(test_data):,} \r\n'
    info(log)

    # Initialize scaler and scale training targets by subtracting mean and dividing standard deviation (regression only)
    if args.dataset.dataset_type == 'regression':
        debug('Fitting scaler')
        train_smiles, train_target = train_data.smiles(), train_data.targets()
        scaler = StandardScaler().fit(X=train_target)
        scaled_targets = scaler.transform(train_target).tolist()
        train_data.set_targets(scaled_targets)
    else:
        scaler = None

    # Setup test set evaluation
    test_smiles, test_targets = test_data.smiles(), test_data.targets()

    # Get loss and metric functions
    loss_func = get_loss_func(args)
    metric_func = get_metric_func(metric=args.dataset.metric)

    # Build models
    model = build_model(args)
    log = f'Number of parameters = {param_count(model)}: '
    debug(log)

    if args.gpu:
        debug("Moving model to cuda")
        model.cuda()
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    else:
        device = torch.device("cpu")

    # Build optimizer
    optimizer = build_optimizer(model, args)
    # Build scheduler
    scheduler = build_lr_scheduler(optimizer, args)

    best_score = float('inf') if args.dataset.metric in ['rmse', 'mae', 'mse', 'cross_entropy'] else -float('inf')
    best_test_score = float('inf') if args.dataset.metric in ['rmse', 'mae', 'mse', 'cross_entropy'] else -float('inf')
    best_val_epoch, best_test_epoch, n_iter = 0, 0, 0

    if args.dataset.dataset_type == 'multiclass':
        sum_test_preds = np.zeros((len(test_smiles), args.model.num_tasks, args.dataset.multiclass_num_classes))
    else:
        sum_test_preds = np.zeros((len(test_smiles), args.model.num_tasks))

    collator = Collator()

    train_loader = DataLoader(train_data, batch_size=args.train.batch_size, shuffle=True, drop_last=True, collate_fn=collator,
                              num_workers=args.train.num_worker)
    val_loader = DataLoader(val_data, batch_size=args.train.batch_size, collate_fn=collator, num_workers=args.train.num_worker)
    test_loader = DataLoader(test_data, batch_size=args.train.batch_size, collate_fn=collator, num_workers=args.train.num_worker)

    for epoch in tqdm(trange(args.train.epochs)):
        train_loss, loss_1, loss_2, loss_3, loss_4 = train(model=model, data=train_loader, args=args, loss_func=loss_func, optimizer=optimizer,
                                                           scheduler=scheduler, n_iter=n_iter, device=device)

        if isinstance(scheduler, ExponentialLR):
            scheduler.step()

        val_scores = evaluate(
            model=model,
            data=val_loader,
            num_tasks=args.model.num_tasks,
            metric_func=metric_func,
            batch_size=args.train.batch_size,
            dataset_type=args.dataset.dataset_type,
            scaler=scaler,
            logger=logger
        )

        # Average validation score
        avg_val_score = np.nanmean(val_scores)

        test_preds = predict(
            model=model,
            data=test_loader,
            batch_size=args.train.batch_size,
            scaler=scaler
        )
        test_scores = evaluate_predictions(
            preds=test_preds,
            targets=test_targets,
            num_tasks=args.model.num_tasks,
            metric_func=metric_func,
            dataset_type=args.dataset.dataset_type,
            logger=logger
        )

        # Average test score
        avg_test_score = np.nanmean(test_scores)
        info(f'Epoch {epoch} Validation {args.dataset.metric} = {avg_val_score:.6f} test {args.dataset.metric} = {avg_test_score:.6f}')

        if args.train.show_individual_scores:
            for task_name, val_score in zip(args.model.task_names, val_scores):
                debug(f'Validation {task_name} {args.dataset.metric} = {val_score:.6f}')

        # Save model checkpoint if improved validation score
        if args.minimize_score and avg_val_score < best_score or \
                not args.minimize_score and avg_val_score > best_score:
            best_score, best_val_epoch = avg_val_score, epoch
            makedirs(os.path.join(args.save_path, args.train.save_path))
            save_checkpoint(os.path.join(args.save_path, args.train.save_path, 'model.pt'), model, scaler, args)

        if args.minimize_score and avg_test_score < best_test_score or \
                not args.minimize_score and avg_test_score > best_test_score:
            best_test_score, best_test_epoch = avg_test_score, epoch

    info(f'Model  best validation {args.dataset.metric} = {best_score:.6f} on epoch {best_val_epoch}')
    info(f'Model  best test {args.dataset.metric} = {best_test_score:.6f} on epoch {best_test_epoch}')
    test_preds = predict(
        model=model,
        data=test_loader,
        batch_size=args.train.batch_size,
        scaler=scaler
    )
    test_scores = evaluate_predictions(
        preds=test_preds,
        targets=test_targets,
        num_tasks=args.model.num_tasks,
        metric_func=metric_func,
        dataset_type=args.dataset.dataset_type,
    )
    if len(test_preds) != 0:
        sum_test_preds += np.array(test_preds)
    avg_test_score = np.nanmean(test_scores)
    info(f'Model  avg test score {args.dataset.metric} = {avg_test_score:.6f}')

    if args.train.show_individual_scores:
        for task_name, test_score in zip(args.model.task_names, test_scores):
            info(f'Model test {task_name} {args.dataset.metric} = {test_score:.6f}')

    del model, data
    return avg_test_score, best_score, best_test_score


def train(model, data, args, loss_func, optimizer, scheduler, n_iter, device):
    model.train()
    loss_sum = 0
    loss1_sum, loss2_sum, loss3_sum, loss4_sum = 0, 0, 0, 0
    for batch_idx, batch_data in enumerate(data):
        smiles_batch, mol_batch, target_batch = batch_data.smiles(), batch_data.mols(), batch_data.targets()
        batch = [smiles_batch, mol_batch]
        mask = torch.Tensor([[x is not None for x in tb] for tb in target_batch])
        targets = torch.Tensor([[0 if x is None else x for x in tb] for tb in target_batch])

        if args.gpu:
            mask, targets = mask.cuda(), targets.cuda()

        class_weights = torch.ones(targets.shape)

        if args.gpu:
            class_weights = class_weights.cuda()

        model.zero_grad()

        if args.train.use_geometric:
            p1, p2, z, max_loss, preds = model(batch, True)
            loss1 = torch.cat(
                [loss_func(preds[:, target_index], targets[:, target_index]).unsqueeze(0) for target_index in
                 range(preds.size(1))], dim=0)
            loss2, acc_2 = dual_CL(p1, p2, args)
            loss3 = D(p1, z) / 2 + D(p1, z) / 2
            loss = loss1.sum() + loss2 + loss3 * (1 - args.model.tau) + max_loss * args.model.tau
            loss1_sum += loss1.sum()
            loss2_sum += loss2
            loss3_sum += loss3 * (1 - args.model.tau)
            loss4_sum += max_loss * args.model.tau
        else:
            p1, p2, z, _, preds = model(batch, True)
            if args.model.num_tasks == 1:
                loss1 = loss_func(preds, targets) * class_weights * mask
            else:
                loss1 = torch.cat(
                    [loss_func(preds[:, target_index], targets[:, target_index]).unsqueeze(0) for target_index in
                     range(preds.size(1))], dim=0)

            loss2, acc_2 = dual_CL(p1, p2, args)
            loss3 = D(p1, z) / 2 + D(p1, z) / 2
            loss = loss1.sum() * args.model.alpha + loss2 * (1 - args.model.alpha) + loss3

        loss = loss.sum() / mask.sum()

        loss_sum += loss.item()

        loss.backward()
        optimizer.step()
        if isinstance(scheduler, NoamLR):
            scheduler.step()

    return loss_sum, loss1_sum, loss2_sum, loss3_sum, loss4_sum


def create_logger(cfg):
    """
    Create the logger
    """
    now = datetime.now()
    day = str(now.month) + str(now.day)
    log_path = os.path.join(cfg.pro_path, 'res', 'log', day, cfg.dataset.name)
    filename = cfg.dataset.name + '_' + cfg.dataset.metric + '_' + str(cfg.train.batch_size) + '_' + str(int(time()))
    cfg.log_files = os.path.join(log_path, filename + '.txt')
    cfg.log_path = log_path
    makedirs(log_path)

    logging.basicConfig(filename=os.path.join(log_path, filename + '.log'),
                        filemode="w", format="%(asctime)s %(name)s:%(levelname)s:%(message)s",
                        datefmt="%d-%m-%Y %H:%M:%S", level=logging.DEBUG)

    logger = logging.getLogger(cfg.dataset.name)
    handler = logging.StreamHandler()
    handler.setLevel(logging.DEBUG)
    formatter = logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    return logger


def main():
    cur_path = os.getcwd()
    parent_path = os.path.dirname(cur_path)
    # load configuration
    args = parse_train_args()
    cfg_path = os.path.join(cur_path, args.cfg_file)
    with open(cfg_path, 'r') as f:
        config = yaml.safe_load(f)
    cfg = EasyDict(config)
    cfg.seed = args.seed
    cfg.pro_path = parent_path

    if cfg.gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg.cuda)

    cfg.fatom_dim = get_atom_fdim()
    cfg.fbond_dim = get_bond_fdim()

    logger = create_logger(cfg)

    data_path = os.path.join(cfg.pro_path, cfg.dataset.data_path, cfg.dataset.name)
    data = get_data(path=data_path, args=cfg, max_data_size=cfg.dataset.max_data_size, logger=logger)

    args.save_path = os.path.join(cfg.log_path, f'run_0')
    cfg.save_path = args.save_path
    cfg.seed = args.seed
    makedirs(args.save_path)
    avg_score, model_score, model_test_score = run_training(data, cfg, logger)

    logger.info(f'Overall model test {avg_score :.6f} = {model_score:.6f} +/- {model_test_score:.6f}')


if __name__ == '__main__':
    main()
