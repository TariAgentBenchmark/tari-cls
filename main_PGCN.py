# -------------------------------------
# 主程序入口
# Date: 2024.4.24
# Author: Ming Jin
# All Rights Reserved
# -------------------------------------
from __future__ import division
from __future__ import print_function

import time
import logging
import os
import numpy as np
import torch
import datetime

from torch.autograd import Variable
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from torch.nn.parameter import Parameter
import pytorch_warmup as warmup

from args import *
from model_PGCN import PGCN
from dataloader import load_data_de, load_data_inde
from utils import CE_Label_Smooth_Loss, EnhancedFocalLoss, EnsembleModel, EnsembleTrainer, set_logging_config, save_checkpoint
from node_location import convert_dis_m, get_ini_dis_m, return_coordinates
from node_location import convert_dis_m, get_ini_dis_m, return_coordinates
from node_location import convert_dis_m1, get_ini_dis_m1, return_coordinates1

np.set_printoptions(threshold=np.inf)


class Trainer(object):

    def __init__(self, args, subject_name):
        self.args = args
        self.subject_name = subject_name

    def train(self, data_and_label):
        logger = logging.getLogger("train")
        laplacian_array = []  # 存放该subject优化后的laplacian matrix 列表

        # 数据标准化
        x_tr = data_and_label["x_tr"]
        x_ts = data_and_label["x_ts"]

        mean = np.mean(x_tr, axis=(0, 2), keepdims=True)
        std = np.std(x_tr, axis=(0, 2), keepdims=True) + 1e-8
        x_tr = (x_tr - mean) / std
        x_ts = (x_ts - mean) / std

        train_set = TensorDataset(
            torch.from_numpy(x_tr).type(torch.FloatTensor),
            torch.from_numpy(data_and_label["y_tr"]).type(torch.FloatTensor)
        )
        val_set = TensorDataset(
            torch.from_numpy(x_ts).type(torch.FloatTensor),
            torch.from_numpy(data_and_label["y_ts"]).type(torch.FloatTensor)
        )

        train_loader = DataLoader(train_set, batch_size=self.args.batch_size, shuffle=True, drop_last=True)
        val_loader = DataLoader(val_set, batch_size=self.args.batch_size, shuffle=True, drop_last=False)

        # 局部视野的邻接矩阵
        adj_matrix = Parameter(torch.FloatTensor(convert_dis_m(get_ini_dis_m(), 9))).to(self.args.device)
        adj_matrix1 = Parameter(torch.FloatTensor(convert_dis_m1(get_ini_dis_m1(), 9))).to(self.args.device)

        # 返回节点的绝对坐标
        coordinate_matrix = torch.FloatTensor(return_coordinates()).to(self.args.device)

        #####################################################################################
        # 2.define model
        #####################################################################################
        
        # 根据参数选择使用单个模型还是集成模型
        if self.args.use_ensemble:
            logger.info(f"Using ensemble of {self.args.num_models} models")
            model = EnsembleModel(PGCN, self.args, adj_matrix, adj_matrix1, coordinate_matrix, num_models=self.args.num_models)
            ensemble_trainer = EnsembleTrainer(model, self.args)
            model = model.to(self.args.device)
            optimizer = None  # 集成模型使用自己的优化器管理
        else:
            logger.info("Using single PGCN model")
            model = PGCN(self.args, adj_matrix, adj_matrix1, coordinate_matrix)

            # 模型参数分组（仅对单个模型）
            lap_params, local_params, weight_params = [], [], []
            for pname, p in model.named_parameters():
                if str(pname) == "adj":
                    lap_params += [p]
                elif "local" in str(pname):
                    local_params += [p]
                else:
                    weight_params += [p]

            # 使用AdamW优化器
            optimizer = optim.AdamW([
                {'params': lap_params, 'lr': self.args.beta},
                {'params': local_params, 'lr': self.args.lr},
                {'params': weight_params, 'lr': self.args.lr},
            ], betas=(0.9, 0.999), weight_decay=self.args.weight_decay)
            
            model = model.to(self.args.device)

        # 根据参数选择损失函数
        if self.args.use_focal_loss:
            logger.info("Using Enhanced Focal Loss")
            _loss = EnhancedFocalLoss(
                classes=self.args.n_class, 
                alpha=self.args.focal_alpha, 
                gamma=self.args.focal_gamma, 
                epsilon=0.1, 
                lambda_energy=self.args.lambda_total
            ).to(self.args.device)
        else:
            logger.info("Using standard Label Smooth Loss")
            _loss = CE_Label_Smooth_Loss(classes=self.args.n_class, epsilon=self.args.epsilon).to(self.args.device)

        #############################################################################
        # 3.start train
        #############################################################################
        train_epoch = self.args.epochs

        # 学习率调度器：余弦退火（仅对单个模型）
        if not self.args.use_ensemble:
            lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=train_epoch,
                eta_min=1e-6
            )
            warmup_scheduler = warmup.UntunedLinearWarmup(optimizer)
            warmup_scheduler.last_step = -1
        else:
            lr_scheduler = None
            warmup_scheduler = None

        best_val_acc = 0

        early_stop_counter = 0

        for epoch in range(train_epoch):
            epoch_start_time = time.time()
            train_acc = 0
            train_loss = 0
            val_loss = 0
            val_acc = 0

            ###################
            # 训练阶段
            ###################
            if self.args.use_ensemble:
                # 集成模型训练
                model.train_individual_models()
                for i, (x, y) in enumerate(train_loader):
                    x, y = x.to(self.args.device), y.to(device=self.args.device, dtype=torch.int64)
                    if np.random.rand() > 0.5:
                        nse = torch.randn_like(x) * 0.005
                        x = x + nse

                    # 使用集成训练器
                    avg_loss, individual_losses = ensemble_trainer.train_step(x, y, _loss)
                    
                    # 计算集成预测准确率
                    output, _, _ = model(x)
                    preds = torch.argmax(output, dim=1)
                    train_acc += torch.sum(preds == y).item()
                    train_loss += avg_loss * y.size(0)
            else:
                # 单个模型训练
                model.train()
                for i, (x, y) in enumerate(train_loader):
                    x, y = x.to(self.args.device), y.to(device=self.args.device, dtype=torch.int64)
                    if np.random.rand() > 0.5:
                        nse = torch.randn_like(x) * 0.005
                        x = x + nse

                    optimizer.zero_grad()

                    output, lap_1, energy_dict = model(x)
                    
                    # 根据损失函数类型传递参数
                    if self.args.use_focal_loss:
                        loss = _loss(output, y, energy=energy_dict)
                    else:
                        loss = _loss(output, y)
                    
                    loss.backward()

                    # 梯度裁剪
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                    optimizer.step()

                    if i < len(train_loader) - 1 and warmup_scheduler is not None:
                        with warmup_scheduler.dampening():
                            pass

                    # 计算准确率
                    preds = torch.argmax(output, dim=1)
                    train_acc += torch.sum(preds == y).item()
                    train_loss += loss.item() * y.size(0)

            # 计算平均训练损失和准确率
            train_acc = train_acc / len(train_set)
            train_loss = train_loss / len(train_set)

            ###################
            # 验证阶段
            ###################
            if self.args.use_ensemble:
                # 集成模型验证
                model.eval_individual_models()
                with torch.no_grad():
                    for j, (a, b) in enumerate(val_loader):
                        a, b = a.to(self.args.device), b.to(device=self.args.device, dtype=torch.int64)
                        output, lap, energy_dict = model(a)

                        # 计算损失
                        if self.args.use_focal_loss:
                            batch_loss = _loss(output, b, energy=energy_dict)
                        else:
                            batch_loss = _loss(output, b)
                        
                        val_loss += batch_loss.item() * b.size(0)

                        preds = torch.argmax(output, dim=1)
                        val_acc += torch.sum(preds == b).item()
            else:
                # 单个模型验证
                model.eval()
                with torch.no_grad():
                    for j, (a, b) in enumerate(val_loader):
                        a, b = a.to(self.args.device), b.to(device=self.args.device, dtype=torch.int64)
                        output, lap, energy_dict = model(a)

                        # 根据损失函数类型传递参数
                        if self.args.use_focal_loss:
                            batch_loss = _loss(output, b, energy=energy_dict)
                        else:
                            batch_loss = _loss(output, b)
                        
                        val_loss += batch_loss.item() * b.size(0)

                        preds = torch.argmax(output, dim=1)
                        val_acc += torch.sum(preds == b).item()

            val_acc = val_acc / len(val_set)
            val_loss = val_loss / len(val_set)

            # 更新学习率
            if not self.args.use_ensemble:
                with warmup_scheduler.dampening():
                    lr_scheduler.step()
            else:
                ensemble_trainer.step_schedulers()

            # 检查是否是最佳模型
            is_best_acc = 0
            if val_acc > best_val_acc:
                best_val_acc = val_acc

                is_best_acc = 1



            if epoch % 5 == 0:
                if self.args.use_ensemble:
                    # 显示集成模型的学习率信息
                    lr_info = f"Learning rates: {ensemble_trainer.get_learning_rates()}"
                    logger.info("val acc and loss on epoch_{} are: {} and {} ({})".format(epoch, val_acc, val_loss, lr_info))
                else:
                    logger.info("val acc and loss on epoch_{} are: {} and {}".format(epoch, val_acc, val_loss))

            # 保存模型检查点
            if self.args.use_ensemble:
                # 集成模型保存
                optimizer_states = [opt.state_dict() for opt in ensemble_trainer.optimizers]
                save_checkpoint({
                    'iteration': epoch,
                    'enc_module_state_dict': model.state_dict(),
                    'test_acc': val_acc,
                    'optimizers': optimizer_states,
                    'use_ensemble': True,
                    'num_models': self.args.num_models
                }, is_best_acc, self.args.log_dir, self.subject_name)
            else:
                # 单个模型保存
                save_checkpoint({
                    'iteration': epoch,
                    'enc_module_state_dict': model.state_dict(),
                    'test_acc': val_acc,
                    'optimizer': optimizer.state_dict(),
                    'use_ensemble': False
                }, is_best_acc, self.args.log_dir, self.subject_name)

            

            if best_val_acc == 1:
                break

        return best_val_acc, laplacian_array


def main():
    args = parse_args()
    print("")
    print(f"Current device is {args.device}.")

    # 设置随机种子
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
        torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # 将当前的实验结果存储到按秒组织的文件夹中
    datatime_path = (datetime.datetime.now() + datetime.timedelta(hours=8)).strftime('%Y-%m-%d-%H:%M:%S')
    args.log_dir = os.path.join(args.log_dir, args.dataset, datatime_path)
    set_logging_config(args.log_dir)
    logger = logging.getLogger("main")
    logger.info("Logs and checkpoints will be saved to：{}".format(args.log_dir))

    acc_list = []
    acc_dic = {}
    count = 0
    true_path = os.path.join(args.datapath, str(args.session))
    for subject in os.listdir(true_path):
        count += 1

        # load data of every single subject, 对于de和inde的设定，所读取的数据有所区别
        data_and_label = None
        subject_name = str(subject).strip('.npy')
        if args.mode == "dependent":
            logger.info(f"Dependent experiment on {count}th subject : {subject_name}")
            data_and_label = load_data_de(true_path, subject)
        elif args.mode == "independent":
            logger.info(f"Independent experiment on {count}th subject : {subject_name}")
            data_and_label = load_data_inde(true_path, subject)
        else:
            raise ValueError("Wrong mode selected.")

        # 添加数据检查
        if data_and_label["x_tr"].shape[0] == 0 or data_and_label["x_ts"].shape[0] == 0:
            logger.warning(f"Skipping subject {subject_name} due to empty data")
            continue

        trainer = Trainer(args, subject_name)
        valAcc, lap_array = trainer.train(data_and_label)

        acc_list.append(valAcc)
        lap_array = np.array(lap_array)
        acc_dic[subject_name] = valAcc
        logger.info("Current best acc is : {}".format(acc_dic))
        logger.info("Current average acc is : {}, std is : {}".format(np.mean(acc_list), np.std(acc_list, ddof=1)))


if __name__ == "__main__":
    main()