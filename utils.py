import warnings
import os



import datetime
import logging
import shutil
import numpy as np
import einops

import torch

import torch
import torch.nn as nn
import torch.nn.functional as F

import torch
import torch.nn as nn
import torch.nn.functional as F


class CE_Label_Smooth_Loss(nn.Module):
    def __init__(self, classes=3, epsilon=0.14, lambda_energy=0.01):
        """
        :param classes: 分类类别数
        :param epsilon: 标签平滑参数
        :param lambda_energy: 能量损失的权重系数
        """
        super(CE_Label_Smooth_Loss, self).__init__()
        self.classes = classes
        self.epsilon = epsilon
        self.lambda_energy = lambda_energy

    def forward(self, input, target, energy=None):
        # 计算标签平滑的交叉熵损失
        log_prob = F.log_softmax(input, dim=-1)
        weight = input.new_ones(input.size()) * self.epsilon / (input.size(-1) - 1.)
        weight.scatter_(-1, target.unsqueeze(-1), 1. - self.epsilon)
        ce_loss = (-weight * log_prob).sum(dim=-1).mean()

        # 处理能量损失项
        if energy is not None:
            if isinstance(energy, dict):
                energy = sum(v.mean() for v in energy.values())
            if not torch.is_tensor(energy):
                energy = torch.tensor(energy, device=input.device, dtype=torch.float32)

            # 对能量进行归一化，使其数值保持在合理范围
            energy = F.relu(energy)  # 使能量保持非负
            energy = energy / (energy.detach().mean() + 1e-6)  # 标准化（归一化）

            # 限制能量项在 [-0.5, 0.5] 的范围内
            energy = torch.tanh(energy)  # 通过tanh将值限制在 [-1, 1]
            energy = energy * 0.5  # 将范围从 [-1, 1] 缩放到 [-0.5, 0.5]

            # 计算最终的损失函数
            loss = ce_loss + self.lambda_energy * energy
        else:
            loss = ce_loss

        return loss


class EnhancedFocalLoss(nn.Module):
    """
    增强的Focal Loss，结合标签平滑和能量约束
    主要用于处理类别不平衡问题，提高模型准确率
    """
    def __init__(self, classes=4, alpha=0.25, gamma=2.0, epsilon=0.1, lambda_energy=0.01):
        super(EnhancedFocalLoss, self).__init__()
        self.classes = classes
        self.alpha = alpha
        self.gamma = gamma  # Focal Loss参数，控制难易样本的权重
        self.epsilon = epsilon  # 标签平滑参数
        self.lambda_energy = lambda_energy
        
        # 如果alpha是数值，转换为tensor
        if isinstance(alpha, (float, int)):
            self.alpha = torch.ones(classes) * alpha
        elif isinstance(alpha, list):
            self.alpha = torch.tensor(alpha, dtype=torch.float32)
        else:
            self.alpha = alpha

    def forward(self, input, target, energy=None):
        """
        Args:
            input: 模型输出 [N, C]
            target: 真实标签 [N]
            energy: 可选的能量项
        """
        device = input.device
        if hasattr(self, 'alpha'):
            self.alpha = self.alpha.to(device)
        
        # 1. 标签平滑处理
        smooth_target = self._label_smoothing(input, target)
        
        # 2. 计算Focal Loss
        ce_loss = F.cross_entropy(input, target, reduction='none')
        pt = torch.exp(-ce_loss)  # 预测概率
        
        # 获取对应类别的alpha权重
        if self.alpha is not None:
            alpha_t = self.alpha[target]
            focal_loss = alpha_t * (1 - pt) ** self.gamma * ce_loss
        else:
            focal_loss = (1 - pt) ** self.gamma * ce_loss
            
        focal_loss = focal_loss.mean()
        
        # 3. 添加标签平滑项
        log_prob = F.log_softmax(input, dim=-1)
        smooth_loss = -(smooth_target * log_prob).sum(dim=-1).mean()
        
        # 4. 组合损失
        total_loss = 0.7 * focal_loss + 0.3 * smooth_loss
        
        # 5. 处理能量损失项
        if energy is not None:
            if isinstance(energy, dict):
                energy = sum(v.mean() for v in energy.values())
            if not torch.is_tensor(energy):
                energy = torch.tensor(energy, device=input.device, dtype=torch.float32)

            # 能量正则化
            energy = F.relu(energy)
            energy = energy / (energy.detach().mean() + 1e-6)
            energy = torch.tanh(energy) * 0.5
            
            total_loss = total_loss + self.lambda_energy * energy
            
        return total_loss
    
    def _label_smoothing(self, input, target):
        """标签平滑处理"""
        confidence = 1.0 - self.epsilon
        smooth_target = torch.full_like(input, self.epsilon / (self.classes - 1))
        smooth_target.scatter_(1, target.unsqueeze(1).long(), confidence)
        return smooth_target


class EnsembleModel(nn.Module):
    """
    模型集成类，训练多个PGCN模型并集成预测结果
    """
    def __init__(self, model_class, args, local_au_adj, local_geo_adj, coor, num_models=3):
        super(EnsembleModel, self).__init__()
        self.num_models = num_models
        self.models = nn.ModuleList()
        
        # 创建多个具有不同初始化的模型
        for i in range(num_models):
            # 设置不同的随机种子以获得不同的初始化
            torch.manual_seed(42 + i * 1000)
            model = model_class(args, local_au_adj, local_geo_adj, coor)
            self.models.append(model)
        
        # 恢复原始随机种子
        torch.manual_seed(42)
        
    def forward(self, x, return_individual=False):
        """
        前向传播
        Args:
            x: 输入数据
            return_individual: 是否返回单个模型的预测
        """
        outputs = []
        lap_matrices = []
        energies = []
        
        for model in self.models:
            output, lap_matrix, energy_dict = model(x)
            outputs.append(F.softmax(output, dim=1))  # 软投票
            lap_matrices.append(lap_matrix)
            energies.append(energy_dict)
        
        # 集成预测 - 平均软投票
        ensemble_output = torch.stack(outputs).mean(dim=0)
        ensemble_logits = torch.log(ensemble_output + 1e-8)  # 转换回logits
        
        # 返回集成结果
        avg_lap_matrix = torch.stack(lap_matrices).mean(dim=0)
        
        # 合并能量字典
        combined_energy = {}
        for key in energies[0].keys():
            combined_energy[key] = torch.stack([e[key] for e in energies]).mean(dim=0)
        
        if return_individual:
            return ensemble_logits, avg_lap_matrix, combined_energy, outputs
        else:
            return ensemble_logits, avg_lap_matrix, combined_energy
    
    def train_individual_models(self):
        """设置所有模型为训练模式"""
        for model in self.models:
            model.train()
    
    def eval_individual_models(self):
        """设置所有模型为评估模式"""  
        for model in self.models:
            model.eval()


class EnsembleTrainer:
    """
    集成训练器，管理多个模型的训练过程
    """
    def __init__(self, ensemble_model, args):
        self.ensemble_model = ensemble_model
        self.args = args
        self.optimizers = []
        self.schedulers = []
        
        # 为每个模型创建独立的优化器
        for model in ensemble_model.models:
            optimizer = torch.optim.Adam(
                model.parameters(),
                lr=args.lr,
                weight_decay=args.weight_decay
            )
            self.optimizers.append(optimizer)
            
            # 为每个优化器创建学习率调度器
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=args.epochs,
                eta_min=1e-6
            )
            self.schedulers.append(scheduler)
    
    def train_step(self, x, y, loss_fn):
        """
        训练步骤 - 同时训练所有模型
        """
        total_loss = 0
        individual_losses = []
        
        for i, (model, optimizer) in enumerate(zip(self.ensemble_model.models, self.optimizers)):
            optimizer.zero_grad()
            
            # 前向传播
            output, _, energy_dict = model(x)
            
            # 计算损失
            if hasattr(loss_fn, 'forward') and 'energy' in loss_fn.forward.__code__.co_varnames:
                loss = loss_fn(output, y, energy=energy_dict)
            else:
                loss = loss_fn(output, y)
            
            # 反向传播
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            individual_losses.append(loss.item())
            total_loss += loss.item()
        
        return total_loss / len(self.ensemble_model.models), individual_losses
    
    def step_schedulers(self):
        """更新所有学习率调度器"""
        for scheduler in self.schedulers:
            scheduler.step()
    
    def get_learning_rates(self):
        """获取所有模型当前的学习率"""
        return [optimizer.param_groups[0]['lr'] for optimizer in self.optimizers]


def set_logging_config(logdir):
    """
    logging configuration
    :param logdir:
    :return:
    """
    def beijing(sec, what):
        beijing_time = datetime.datetime.now() + datetime.timedelta(hours=8)
        return beijing_time.timetuple()


    if not os.path.exists(logdir):
        os.makedirs(logdir)

    logging.Formatter.converter = beijing

    logging.basicConfig(format="[%(asctime)s] [%(name)s] %(message)s",
                        level=logging.INFO,
                        handlers=[logging.FileHandler(os.path.join(logdir, ("log.txt"))),
                                  logging.StreamHandler(os.sys.stdout)])


def save_checkpoint(state, is_best, dir, subject_name):
    """
    save the checkpoint during training stage
    :param state: content to be saved
    :param is_best: if model's performance is the best at current step
    :param exp_name: experiment name
    :return: None
    """
    torch.save(state, os.path.join(f'{dir}', f'{subject_name}_checkpoint.pth.tar'))
    if is_best:
        shutil.copyfile(os.path.join(f'{dir}', f'{subject_name}_checkpoint.pth.tar'),
                        os.path.join(f'{dir}', f'{subject_name}_model_best.pth.tar'))


def normalize_adj(adj):

    D = torch.diag(torch.sum(adj, dim=1))
    D_ = torch.diag(torch.diag(1 / torch.sqrt(D))) # D^(-1/2)
    lap_matrix = torch.matmul(D_, torch.matmul(adj, D_))

    return lap_matrix


# def de_train_test_split_3fold(data, label, index1, index2, config):

#     x_train = np.array([])
#     x_test = np.array([])
#     y_train = np.array([])
#     y_test = np.array([])

#     # if str(config["dataset_name"]) == "SEED5":
#     #     new_data = split_eye_data(data, config["sup_node_num"])

#     new_data = data[:,:310]
#     new_data = einops.rearrange(new_data, "w (h c) -> w h c", c=5)  # (235,62,5)



#     x1 = new_data[:index1]
#     x2 = new_data[index1:index2]
#     x3 = new_data[index2:]

#     y1 = label[:index1]
#     y2 = label[index1:index2]
#     y3 = label[index2:]

#     if config["cfold"] == 1:
#         x_train = np.append(x2, x3, axis=0)
#         x_test = x1
#         y_train = np.append(y2, y3, axis=0)
#         y_test = y1

#     elif config["cfold"] == 2:
#         x_train = np.append(x1, x3, axis=0)
#         x_test = x2
#         y_train = np.append(y1, y3, axis=0)
#         y_test = y2

#     else:
#         x_train = np.append(x1, x2, axis=0)
#         x_test = x3
#         y_train = np.append(y1, y2, axis=0)
#         y_test = y3


#     data_and_label = {"x_train": x_train,
#                       "x_test": x_test,
#                       "y_train": y_train,
#                       "y_test": y_test}

#     return data_and_label


# class Data_split(object):

#     def __init__(self, args):
#         super(Data_split, self).__init__()
#         self.args = args
#         self.subject_index = self.args.subject_index
#         self.sample_list = self.args.dataloader.sampleList
#         self.label_list = self.args.dataloader.labelList
#         self.split_index = self.args.dataloader.split_index[self.subject_index] # for dependent only


#         self.data_and_label = None
#         if self.args.mode.upper() == "DEPENDENT":
#             self.data_and_label = self.de_train_test_split()

#         if self.args.mode.upper() == "INDEPENDENT":
#             self.data_and_label = self.inde_train_test_split()


#     ## for dependent experiment
#     def de_train_test_split(self):

#         x_train = self.sample_list[self.subject_index][:self.split_index]
#         x_test = self.sample_list[self.subject_index][self.split_index:]
#         y_train = self.label_list[self.subject_index][:self.split_index]
#         y_test = self.label_list[self.subject_index][self.split_index:]

#         data_and_label = {"x_train": x_train,
#                           "x_test": x_test,
#                           "y_train": y_train,
#                           "y_test": y_test}

#         return data_and_label

#     ## for independent experiment
#     def inde_train_test_split(self):
#         x_train, x_test, y_train, y_test = np.array([]), np.array([]), \
#                                            np.array([]), np.array([])

#         for j in range(len(self.sample_list)):
#             if j == self.subject_index:
#                 x_test = self.sample_list[j]
#                 y_test = self.label_list[j]
#             else:
#                 if x_train.shape[0] == 0:
#                     x_train = self.sample_list[j]
#                     y_train = self.label_list[j]
#                 else:
#                     x_train = np.append(x_train, self.sample_list[j], axis=0)
#                     y_train = np.append(y_train, self.label_list[j], axis=0)

#         data_and_label = {"x_train": x_train,
#                           "x_test": x_test,
#                           "y_train": y_train,
#                           "y_test": y_test}

#         return data_and_label


class EarlyStopping:
    """Early stops the training if validation loss doesn't improve after a given patience."""
    def __init__(self, patience=20, verbose=False, delta=0, path='checkpoint.pt', trace_func=print):
        """
        Args:
            patience (int): How long to wait after last time validation loss improved.
                            Default: 7
            verbose (bool): If True, prints a message for each validation loss improvement.
                            Default: False
            delta (float): Minimum change in the monitored quantity to qualify as an improvement.
                            Default: 0
            path (str): Path for the checkpoint to be saved to.
                            Default: 'checkpoint.pt'
            trace_func (function): trace print function.
                            Default: print
        """
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_acc_max = np.Inf
        self.delta = delta
        self.path = path
        self.trace_func = trace_func

    def __call__(self, subject_name, val_acc, model, epoch):

        score = val_acc

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(subject_name, val_acc, model, epoch)
        elif score <= self.best_score + self.delta:
            pass
            # self.counter += 1
            # self.trace_func(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            # if self.counter >= self.patience:
            #     self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(subject_name, val_acc, model, epoch)
            self.counter = 0

    def save_checkpoint(self, subject_name, val_acc, model, epoch):
        '''Saves model when validation acc increase.'''
        if self.verbose:
            self.trace_func(f'Validation acc increased ({self.val_acc_max:.6f} --> {val_acc:.6f}) in epoch ({epoch}).  Saving model ...')
        model_save_path = self.path + subject_name + ".pt"
        torch.save(model.state_dict(), model_save_path)
        self.val_acc_max = val_acc

# import warnings
# import os
#
#
#
# import datetime
# import logging
# import shutil
# import numpy as np
# import einops
#
# import torch
#
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
#
#
# class CE_Label_Smooth_Loss(nn.Module):
#     def __init__(self, classes=4, epsilon=0.14, lambda_energy=0.01):
#         """
#         :param classes: 分类类别数
#         :param epsilon: 标签平滑参数
#         :param lambda_energy: 能量损失的权重系数
#         """
#         super(CE_Label_Smooth_Loss, self).__init__()
#         self.classes = classes
#         self.epsilon = epsilon
#         self.lambda_energy = lambda_energy
#
#     def forward(self, input, target, energy=None):
#         # 标签范围调整：从[1, 4]转为[0, 3]
#         target = target - 1
#
#         # print("Target max:", target.max().item())
#         # print("Target min:", target.min().item())
#
#         log_prob = F.log_softmax(input, dim=-1)
#         weight = input.new_ones(input.size()) * self.epsilon / (input.size(-1) - 1.)
#         weight.scatter_(-1, target.unsqueeze(-1), 1. - self.epsilon)
#         ce_loss = (-weight * log_prob).sum(dim=-1).mean()
#
#         if energy is not None:
#             if isinstance(energy, dict):
#                 energy = sum(v.mean() for v in energy.values())
#             if not torch.is_tensor(energy):
#                 energy = torch.tensor(energy, device=input.device, dtype=torch.float32)
#
#             energy = F.relu(energy)
#             energy = energy / (energy.detach().mean() + 1e-6)  # normalize
#             loss = ce_loss + self.lambda_energy * energy
#         else:
#             loss = ce_loss
#
#         return loss
#
#
# def set_logging_config(logdir):
#     """
#     logging configuration
#     :param logdir:
#     :return:
#     """
#     def beijing(sec, what):
#         beijing_time = datetime.datetime.now() + datetime.timedelta(hours=8)
#         return beijing_time.timetuple()
#
#
#     if not os.path.exists(logdir):
#         os.makedirs(logdir)
#
#     logging.Formatter.converter = beijing
#
#     logging.basicConfig(format="[%(asctime)s] [%(name)s] %(message)s",
#                         level=logging.INFO,
#                         handlers=[logging.FileHandler(os.path.join(logdir, ("log.txt"))),
#                                   logging.StreamHandler(os.sys.stdout)])
#
#
# def save_checkpoint(state, is_best, dir, subject_name):
#     """
#     save the checkpoint during training stage
#     :param state: content to be saved
#     :param is_best: if model's performance is the best at current step
#     :param exp_name: experiment name
#     :return: None
#     """
#     torch.save(state, os.path.join(f'{dir}', f'{subject_name}_checkpoint.pth.tar'))
#     if is_best:
#         shutil.copyfile(os.path.join(f'{dir}', f'{subject_name}_checkpoint.pth.tar'),
#                         os.path.join(f'{dir}', f'{subject_name}_model_best.pth.tar'))
#
#
# def normalize_adj(adj):
#
#     D = torch.diag(torch.sum(adj, dim=1))
#     D_ = torch.diag(torch.diag(1 / torch.sqrt(D))) # D^(-1/2)
#     lap_matrix = torch.matmul(D_, torch.matmul(adj, D_))
#
#     return lap_matrix
#
#
# # def de_train_test_split_3fold(data, label, index1, index2, config):
#
# #     x_train = np.array([])
# #     x_test = np.array([])
# #     y_train = np.array([])
# #     y_test = np.array([])
#
# #     # if str(config["dataset_name"]) == "SEED5":
# #     #     new_data = split_eye_data(data, config["sup_node_num"])
#
# #     new_data = data[:,:310]
# #     new_data = einops.rearrange(new_data, "w (h c) -> w h c", c=5)  # (235,62,5)
#
#
#
# #     x1 = new_data[:index1]
# #     x2 = new_data[index1:index2]
# #     x3 = new_data[index2:]
#
# #     y1 = label[:index1]
# #     y2 = label[index1:index2]
# #     y3 = label[index2:]
#
# #     if config["cfold"] == 1:
# #         x_train = np.append(x2, x3, axis=0)
# #         x_test = x1
# #         y_train = np.append(y2, y3, axis=0)
# #         y_test = y1
#
# #     elif config["cfold"] == 2:
# #         x_train = np.append(x1, x3, axis=0)
# #         x_test = x2
# #         y_train = np.append(y1, y3, axis=0)
# #         y_test = y2
#
# #     else:
# #         x_train = np.append(x1, x2, axis=0)
# #         x_test = x3
# #         y_train = np.append(y1, y2, axis=0)
# #         y_test = y3
#
#
# #     data_and_label = {"x_train": x_train,
# #                       "x_test": x_test,
# #                       "y_train": y_train,
# #                       "y_test": y_test}
#
# #     return data_and_label
#
#
# # class Data_split(object):
#
# #     def __init__(self, args):
# #         super(Data_split, self).__init__()
# #         self.args = args
# #         self.subject_index = self.args.subject_index
# #         self.sample_list = self.args.dataloader.sampleList
# #         self.label_list = self.args.dataloader.labelList
# #         self.split_index = self.args.dataloader.split_index[self.subject_index] # for dependent only
#
#
# #         self.data_and_label = None
# #         if self.args.mode.upper() == "DEPENDENT":
# #             self.data_and_label = self.de_train_test_split()
#
# #         if self.args.mode.upper() == "INDEPENDENT":
# #             self.data_and_label = self.inde_train_test_split()
#
#
# #     ## for dependent experiment
# #     def de_train_test_split(self):
#
# #         x_train = self.sample_list[self.subject_index][:self.split_index]
# #         x_test = self.sample_list[self.subject_index][self.split_index:]
# #         y_train = self.label_list[self.subject_index][:self.split_index]
# #         y_test = self.label_list[self.subject_index][self.split_index:]
#
# #         data_and_label = {"x_train": x_train,
# #                           "x_test": x_test,
# #                           "y_train": y_train,
# #                           "y_test": y_test}
#
# #         return data_and_label
#
# #     ## for independent experiment
# #     def inde_train_test_split(self):
# #         x_train, x_test, y_train, y_test = np.array([]), np.array([]), \
# #                                            np.array([]), np.array([])
#
# #         for j in range(len(self.sample_list)):
# #             if j == self.subject_index:
# #                 x_test = self.sample_list[j]
# #                 y_test = self.label_list[j]
# #             else:
# #                 if x_train.shape[0] == 0:
# #                     x_train = self.sample_list[j]
# #                     y_train = self.label_list[j]
# #                 else:
# #                     x_train = np.append(x_train, self.sample_list[j], axis=0)
# #                     y_train = np.append(y_train, self.label_list[j], axis=0)
#
# #         data_and_label = {"x_train": x_train,
# #                           "x_test": x_test,
# #                           "y_train": y_train,
# #                           "y_test": y_test}
#
# #         return data_and_label
#
#
# class EarlyStopping:
#     """Early stops the training if validation loss doesn't improve after a given patience."""
#     def __init__(self, patience=20, verbose=False, delta=0, path='checkpoint.pt', trace_func=print):
#         """
#         Args:
#             patience (int): How long to wait after last time validation loss improved.
#                             Default: 7
#             verbose (bool): If True, prints a message for each validation loss improvement.
#                             Default: False
#             delta (float): Minimum change in the monitored quantity to qualify as an improvement.
#                             Default: 0
#             path (str): Path for the checkpoint to be saved to.
#                             Default: 'checkpoint.pt'
#             trace_func (function): trace print function.
#                             Default: print
#         """
#         self.patience = patience
#         self.verbose = verbose
#         self.counter = 0
#         self.best_score = None
#         self.early_stop = False
#         self.val_acc_max = np.Inf
#         self.delta = delta
#         self.path = path
#         self.trace_func = trace_func
#
#     def __call__(self, subject_name, val_acc, model, epoch):
#
#         score = val_acc
#
#         if self.best_score is None:
#             self.best_score = score
#             self.save_checkpoint(subject_name, val_acc, model, epoch)
#         elif score <= self.best_score + self.delta:
#             pass
#             # self.counter += 1
#             # self.trace_func(f'EarlyStopping counter: {self.counter} out of {self.patience}')
#             # if self.counter >= self.patience:
#             #     self.early_stop = True
#         else:
#             self.best_score = score
#             self.save_checkpoint(subject_name, val_acc, model, epoch)
#             self.counter = 0
#
#     def save_checkpoint(self, subject_name, val_acc, model, epoch):
#         '''Saves model when validation acc increase.'''
#         if self.verbose:
#             self.trace_func(f'Validation acc increased ({self.val_acc_max:.6f} --> {val_acc:.6f}) in epoch ({epoch}).  Saving model ...')
#         model_save_path = self.path + subject_name + ".pt"
#         torch.save(model.state_dict(), model_save_path)
#         self.val_acc_max = val_acc
#
#
# ### utils.py
# import numpy as np
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import scipy.sparse as sp
# from scipy.spatial.distance import cdist
# import os
# import logging
# import shutil
#
# # class CE_Label_Smooth_Loss(nn.Module):
# #     """标签平滑的交叉熵损失模块"""
# #     def __init__(self, classes, epsilon=0.1):
# #         super(CE_Label_Smooth_Loss, self).__init__()
# #         self.classes = classes
# #         self.epsilon = epsilon
# #
# #     def forward(self, pred, target):
# #         print("Target max:", target.max().item())  # 输出目标标签的最大值
# #         print("Target min:", target.min().item())  # 输出目标标签的最小值
# #
# #         # print("target shape:", target.shape)
# #
# #         log_pred = F.log_softmax(pred, dim=1)
# #         print("log_pred shape:", log_pred.shape)
# #         target = torch.zeros_like(log_pred).scatter_(1, target.unsqueeze(1), 1)
# #         target = (1 - self.epsilon) * target + self.epsilon / self.classes
# #         loss = (-target * log_pred).sum(dim=1).mean()
# #         return loss
#
# class FocalLoss(nn.Module):
#     """Focal Loss for imbalanced classification"""
#     def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
#         super(FocalLoss, self).__init__()
#         self.alpha = alpha
#         self.gamma = gamma
#         self.reduction = reduction
#
#     def forward(self, inputs, targets):
#         ce_loss = F.cross_entropy(inputs, targets, reduction='none')
#         pt = torch.exp(-ce_loss)
#         focal_loss = self.alpha * (1-pt)**self.gamma * ce_loss
#
#         if self.reduction == 'mean':
#             return focal_loss.mean()
#         elif self.reduction == 'sum':
#             return focal_loss.sum()
#         return focal_loss
#
# def normalize_adj(adj):
#     """对称归一化邻接矩阵"""
#     rowsum = torch.sum(adj, dim=1)
#     d_inv_sqrt = torch.pow(rowsum, -0.5)
#     d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.
#     d_mat_inv_sqrt = torch.diag(d_inv_sqrt)
#     return torch.mm(torch.mm(d_mat_inv_sqrt, adj), d_mat_inv_sqrt)
#
# def get_laplacian(adj):
#     """计算拉普拉斯矩阵"""
#     # 度矩阵
#     rowsum = torch.sum(adj, dim=1)
#     d_inv_sqrt = torch.pow(rowsum, -0.5)
#     d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.
#     d_mat_inv_sqrt = torch.diag(d_inv_sqrt)
#
#     # 归一化拉普拉斯矩阵
#     norm_adj = torch.mm(torch.mm(d_mat_inv_sqrt, adj), d_mat_inv_sqrt)
#     laplacian = torch.eye(adj.size(0)) - norm_adj
#     return laplacian
#
# def sparse_mx_to_torch_sparse_tensor(sparse_mx):
#     """将scipy稀疏矩阵转换为torch稀疏张量"""
#     sparse_mx = sparse_mx.tocoo().astype(np.float32)
#     indices = torch.from_numpy(
#         np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
#     values = torch.from_numpy(sparse_mx.data)
#     shape = torch.Size(sparse_mx.shape)
#     return torch.sparse.FloatTensor(indices, values, shape)
#
# def normalize_features(features):
#     """行归一化特征矩阵"""
#     rowsum = np.array(features.sum(1))
#     r_inv = np.power(rowsum, -1).flatten()
#     r_inv[np.isinf(r_inv)] = 0.
#     r_mat_inv = sp.diags(r_inv)
#     features = r_mat_inv.dot(features)
#     return features
#
# def euclidean_dist_matrix(coords):
#     """计算欧几里得距离矩阵"""
#     dist_m = cdist(coords, coords, 'euclidean')
#     return dist_m
#
# def gaussian_kernel(dist_matrix, sigma=1.0):
#     """高斯核函数"""
#     return np.exp(-dist_matrix**2 / (2 * sigma**2))
#
# def knn_adjacency_matrix(coords, k=5, sigma=1.0):
#     """
#     基于KNN构建邻接矩阵
#     coords: 节点坐标 [N, 3]
#     k: 最近邻数量
#     sigma: 高斯核参数
#     """
#     n_nodes = coords.shape[0]
#     dist_matrix = euclidean_dist_matrix(coords)
#
#     # 初始化邻接矩阵
#     adj = np.zeros((n_nodes, n_nodes))
#
#     # 对每个节点找到k个最近邻
#     for i in range(n_nodes):
#         indices = np.argsort(dist_matrix[i])[1:k+1]  # 排除自身
#         adj[i, indices] = gaussian_kernel(dist_matrix[i, indices], sigma)
#
#     # 确保对称性
#     adj = np.maximum(adj, adj.T)
#     return adj
#
# def set_logging_config(log_dir):
#     """配置日志记录"""
#     if not os.path.exists(log_dir):
#         os.makedirs(log_dir)
#
#     log_file = os.path.join(log_dir, 'training.log')
#
#     logging.basicConfig(
#         level=logging.INFO,
#         format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
#         handlers=[
#             logging.FileHandler(log_file),
#             logging.StreamHandler()
#         ]
#     )
#
# def save_checkpoint(state, is_best, log_dir, filename='checkpoint.pth.tar'):
#     """保存模型检查点"""
#     if not os.path.exists(log_dir):
#         os.makedirs(log_dir)
#
#     filepath = os.path.join(log_dir, filename)
#     torch.save(state, filepath)
#
#     if is_best:
#         best_filepath = os.path.join(log_dir, 'model_best.pth.tar')
#         shutil.copyfile(filepath, best_filepath)
#
# def accuracy(output, labels):
#     """计算准确率"""
#     preds = output.max(1)[1].type_as(labels)
#     correct = preds.eq(labels).double()
#     correct = correct.sum()
#     return correct / len(labels)
#
# def load_data_de(data_path, subject):
#     """加载依赖实验的数据"""
#     # 这里实现实际的数据加载逻辑
#     # 返回包含训练和测试数据的字典
#     data = np.load(os.path.join(data_path, subject), allow_pickle=True).item()
#     return {
#         'x_tr': data['x_train'],
#         'y_tr': data['y_train'],
#         'x_ts': data['x_test'],
#         'y_ts': data['y_test']
#     }
#
# def load_data_inde(data_path, subject):
#     """加载独立实验的数据"""
#     # 这里实现实际的数据加载逻辑
#     data = np.load(os.path.join(data_path, subject), allow_pickle=True).item()
#     return {
#         'x_tr': data['x_train'],
#         'y_tr': data['y_train'],
#         'x_ts': data['x_test'],
#         'y_ts': data['y_test']
#     }
#
#
# import torch
# import torch.nn as nn
#
# class SEBlock(nn.Module):
#     def __init__(self, channels, reduction=16):
#         super(SEBlock, self).__init__()
#         self.avg_pool = nn.AdaptiveAvgPool1d(1)
#         self.fc = nn.Sequential(
#             nn.Linear(channels, channels // reduction, bias=False),
#             nn.ReLU(inplace=True),
#             nn.Linear(channels // reduction, channels, bias=False),
#             nn.Sigmoid()
#         )
#
#     def forward(self, x):
#         # x: [batch_size, channels, seq_len]
#         b, c, _ = x.size()
#         y = self.avg_pool(x).view(b, c)  # [b, c]
#         y = self.fc(y).view(b, c, 1)
#         return x * y.expand_as(x)
#
#
# def mixup_data(x, y, alpha=0.4, use_cuda=True):
#     """
#     MixUp数据增强
#     :param x: 输入数据
#     :param y: 标签
#     :param alpha: MixUp参数
#     :param use_cuda: 是否使用CUDA
#     :return: 混合后的数据和标签
#     """
#     if alpha > 0:
#         lam = np.random.beta(alpha, alpha)
#     else:
#         lam = 1
#
#     batch_size = x.size()[0]
#     if use_cuda:
#         index = torch.randperm(batch_size).cuda()
#     else:
#         index = torch.randperm(batch_size)
#
#     mixed_x = lam * x + (1 - lam) * x[index, :]
#     y_a, y_b = y, y[index]
#     return mixed_x, y_a, y_b, lam