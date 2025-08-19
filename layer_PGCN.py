import math
import torch
from matplotlib import pyplot as plt
from torch.nn.parameter import Parameter
from torch.nn.modules.module import Module

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
# from einops import rearrange
import math
# from einops import rearrange
import numpy as np

class LocalLayer(Module):
    def __init__(self, in_features, out_features, bias=True):
        super(LocalLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.lrelu = nn.LeakyReLU(0.1)
        self.bias = bias
        self.weight = Parameter(torch.FloatTensor(self.in_features, self.out_features))
        if bias:
            self.bias = Parameter(torch.FloatTensor(self.out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()
    def forward(self, input, lap, is_weight=True):
        if is_weight:
            weighted_feature = torch.einsum('b i j, j d -> b i d', input, self.weight)
            output = torch.einsum('i j, b j d -> b i d', lap, weighted_feature)+self.bias
        else:
            output = torch.einsum('i j, b j d -> b i d', lap, input)
        return output # (batch_size, 62, out_features)

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        self.bias.data.uniform_(-stdv, stdv)

    def __repr__(self):
        return f"{self.__class__.__name__}: {str(self.in_features)} -> {str(self.out_features) }"
class SpatialTransformer(nn.Module):
    def __init__(self, d_model, num_heads, dim_feedforward=256, dropout=0.1):
        super(SpatialTransformer, self).__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.dim_feedforward = dim_feedforward
        # 位置编码层
        self.position_encoder = nn.Linear(3, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.LeakyReLU(0.1)

        # 自注意力机制
        self.self_attn = MultiheadAttention(d_model, num_heads, dropout=dropout)

        # 前馈神经网络
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        # 归一化层
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        # 输出变换层
        self.out_linear = nn.Linear(d_model, 40)

    def forward(self, src, coor):
        # 添加位置编码
        pos = self.position_encoder(coor)#(L,d_model)
        src = src + pos.unsqueeze(0)  # 增加batch维度 (B,L,D_model)
        # 第一个归一化层
        src2 = self.norm1(src)

        # 自注意力
        att_output = self.self_attn(src2, src2, src2) # (B, L, d_model)
        src = src + self.dropout(att_output)

        # 第二个归一化层
        src2 = self.norm2(src)

        # 前馈网络
        src2 = self.linear2(self.activation(self.linear1(src2)))
        src = src + self.dropout(src2)

        # 最终归一化层
        src = self.norm3(src)

        # 输出变换
        return self.out_linear(src) # (B, L, 40)


class MultiheadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.):
        super(MultiheadAttention, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"

        # 线性变换层
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value):
        batch_size = query.size(0)
        tgt_len, src_len = query.size(1), key.size(1)

        # 线性变换
        q = self.q_proj(query)  # [B, T, E]
        k = self.k_proj(key)  # [B, S, E]
        v = self.v_proj(value)  # [B, S, E]

        # 重排为多头形式
        q = rearrange(q, 'b t (h d) -> b h t d', h=self.num_heads)
        k = rearrange(k, 'b s (h d) -> b h s d', h=self.num_heads)
        v = rearrange(v, 'b s (h d) -> b h s d', h=self.num_heads)

        # 计算注意力分数
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = self.dropout(attn_probs)

        # 计算注意力输出
        attn_output = torch.matmul(attn_probs, v)# (B, h, T, d)

        # 组合多头结果
        attn_output = rearrange(attn_output, 'b h t d -> b t (h d)')# (B, T, E)

        # 输出变换
        return self.out_proj(attn_output)


# class DepthwiseLocalLayer(Module):
#     def __init__(self, in_features, out_features, bias=True):
#         super(DepthwiseLocalLayer, self).__init__()
#         self.in_features = in_features
#         self.out_features = out_features
#
#         self.depthwise = nn.Linear(in_features, in_features, bias=False)
#         self.pointwise = nn.Linear(in_features, out_features, bias=bias)
#
#     def forward(self, x, lap, is_weight=True):
#         x = self.depthwise(x)
#         x = torch.einsum('i j, b j d -> b i d', lap, x)
#         x = self.pointwise(x)
#         return x






import torch
import torch.nn as nn
import math
from torch.nn.parameter import Parameter
from einops import rearrange
from sklearn.cluster import KMeans
import numpy as np
import graphpool


class MesoLayer(nn.Module):
    def __init__(self, subgraph_num, num_heads, coordinate, trainable_vector):
        super(MesoLayer, self).__init__()
        self.subgraph_num = subgraph_num
        self.coordinate = coordinate  # [N, 3] 原始电极坐标
        self.emb_size = 30

        self.att_softmax = nn.Softmax(dim=1)

        # 用于meso区域的节点自适应权重
        self.trainable_vec = Parameter(torch.FloatTensor(trainable_vector))
        self.weight = Parameter(torch.FloatTensor(self.emb_size, 10))

        # ISING能量相关参数
        self.prototype = Parameter(torch.FloatTensor(subgraph_num, self.emb_size))  # 可学习的脑区原型向量
        self.temperature = 0.1  # Gumbel-Softmax温度参数

        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.trainable_vec.size(0))
        self.trainable_vec.data.uniform_(-stdv, stdv)
        self.weight.data.uniform_(-stdv, stdv)
        nn.init.xavier_uniform_(self.prototype)

    def forward(self, x):
        # 确保返回三个值
        coarsen_x, coarsen_coor, energy = self.att_coarsen(x)
        return coarsen_x, coarsen_coor, energy

    def compute_ising_energy(self, features, assignments):
        """计算ISING能量函数：低能量表示强功能耦合"""
        # features: [batch_size, N, emb_size]
        # assignments: [batch_size, N, subgraph_num]

        # 计算特征相似性矩阵
        similarity = torch.einsum('b i e, b j e -> b i j', features, features)

        # 计算每个脑区的内部耦合能量
        intra_energy = 0
        for k in range(self.subgraph_num):
            mask = assignments[:, :, k].unsqueeze(1) * assignments[:, :, k].unsqueeze(2)
            intra_energy += -torch.sum(similarity * mask, dim=(1, 2))  # 负相似性求和

        # 标准化能量值
        batch_size = features.size(0)
        node_count = features.size(1)
        intra_energy /= (node_count * (node_count - 1) + 1e-8)

        return intra_energy

    def gumbel_softmax(self, logits, dim=-1):
        """Gumbel-Softmax采样，生成近似one-hot的分配矩阵"""
        gumbels = -torch.empty_like(logits).exponential_().log()  # Gumbel噪声
        gumbel_logits = (logits + gumbels) / self.temperature
        return F.softmax(gumbel_logits, dim=dim)

    def att_coarsen(self, features):
        # features: [batch_size, N, emb_size]
        batch_size, num_nodes, _ = features.shape

        # 1. 基于能量约束的聚类
        # 计算节点特征与脑区原型的相似度
        prototype_scores = torch.einsum('b n e, k e -> b n k', features, self.prototype)

        # 生成分配矩阵 (使用Gumbel-Softmax保证可导)
        assignments = self.gumbel_softmax(prototype_scores)  # [batch_size, N, subgraph_num]

        # 计算当前ISING能量
        ising_energy = self.compute_ising_energy(features, assignments)

        # 2. 能量加权的注意力聚合
        coarsen_feature, coarsen_coordinate = [], []

        for k in range(self.subgraph_num):
            # 获取当前脑区的分配权重 [batch_size, N]
            cluster_weights = assignments[:, :, k]

            # 计算脑区内特征变换
            feature_with_weight = torch.einsum('b j g, g h -> b j h', features, self.weight)

            # 能量加权的注意力机制
            feature_T = rearrange(feature_with_weight, 'b j h -> b h j')
            att_matrix = torch.einsum('b j h, b h i -> b j i', feature_with_weight, feature_T)

            # 应用分配权重作为能量约束
            energy_mask = cluster_weights.unsqueeze(1) * cluster_weights.unsqueeze(2)
            att_matrix = att_matrix * energy_mask

            # 计算注意力权重
            att_weights = torch.sum(att_matrix, dim=2)  # [batch_size, N]
            att_weights = self.att_softmax(att_weights)

            # 特征聚合
            agg_feature = torch.einsum('b j, b j g -> b g', att_weights, features)  # [batch_size, emb_size]

            # 坐标聚合 (使用注意力权重)
            agg_coord = torch.einsum('b j, j c -> b c', att_weights, self.coordinate)  # [batch_size, 3]
            agg_coord = agg_coord.mean(dim=0)  # 跨batch平均 [3]

            coarsen_feature.append(agg_feature.unsqueeze(1))
            coarsen_coordinate.append(agg_coord.unsqueeze(0))

        # 拼接所有脑区结果
        coarsen_features = torch.cat(coarsen_feature, dim=1)  # [batch_size, subgraph_num, emb_size]
        coarsen_coordinates = torch.cat(coarsen_coordinate, dim=0)  # [subgraph_num, 3]

        return coarsen_features, coarsen_coordinates, ising_energy
