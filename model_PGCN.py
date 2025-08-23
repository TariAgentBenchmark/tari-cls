import torch
import torch.nn as nn
from matplotlib import pyplot as plt
import seaborn as sns
from layer_PGCN import LocalLayer, MesoLayer, SpatialTransformer
from utils import normalize_adj


class PGCN(nn.Module):
    def __init__(self, args, local_au_adj, local_geo_adj, coor):
        super(PGCN, self).__init__()

        self.args = args
        self.nclass = args.n_class
        self.dropout_rate = args.dropout
        self.l_relu = args.leakyrelu
        self.adj_eu = local_au_adj
        self.adj_geo = local_geo_adj
        self.coordinate = coor
        # 定义 J 和 h 参数（例如，可以初始化为邻接矩阵和向量）
        self.J = nn.Parameter(torch.randn(70, 70))  # 假设为一个 78x78 的矩阵
        self.h = nn.Parameter(torch.randn(70))  # 假设为一个长度为 78 的向量

        # 欧几里得分支（串联）
        self.local_layer1 = LocalLayer(args.in_feature, out_features=10, bias=True)
        self.local_layer2 = LocalLayer(in_features=10, out_features=15, bias=True)
        self.local_dropout = nn.Dropout(p=self.dropout_rate)
        # 测地线分支（串联）
        # self.local_geo_1 = LocalLayer(args.in_feature, out_features=10, bias=True)
        # self.local_geo_2 = LocalLayer(in_features=10, out_features=15, bias=True)
        # self.fuse_linear = nn.Linear(35, 30)
        # Meso layers
        self.meso_embed = nn.Linear(5, 30)
        self.meso_layer_1 = MesoLayer(subgraph_num=5, num_heads=6,
                                      coordinate=self.coordinate,
                                      trainable_vector=torch.randn(78))
        self.meso_layer_2 = MesoLayer(subgraph_num=3, num_heads=6,
                                      coordinate=self.coordinate,
                                      trainable_vector=torch.randn(54))

        self.meso_dropout = nn.Dropout(0.2)

        # 替换GlobalLayer为SpatialTransformer
        self.spatial_transformer = SpatialTransformer(d_model=30,
                                                      num_heads=5,
                                                      dim_feedforward=128)
        # MLP classifier
        self.mlp0 = nn.Linear(70 * 70, 2048)
        self.mlp1 = nn.Linear(2048, 1024)
        self.mlp2 = nn.Linear(1024, self.nclass)

        # Common modules
        self.bn = nn.BatchNorm1d(1024)
        self.lrelu = nn.LeakyReLU(self.l_relu)
        self.dropout = nn.Dropout(self.dropout_rate)

    def forward(self, x):
        # 1. Local GCN processing
        # 注：normalize_adj需要根据实际情况实现
        lap_matrix1 = normalize_adj(self.adj_eu)
        lap_matrix2 = normalize_adj(self.adj_geo)
        out_local_layer1 = self.lrelu(self.local_layer1(x, lap_matrix1, True))
        out_local_layer2 = self.lrelu(self.local_layer2(out_local_layer1, lap_matrix2, True))
        out_local_layer2 = self.dropout(out_local_layer2)
        # print("out_eu_1", out_eu_1.shape)
        # print("out_eu_2", out_eu_2.shape)
        # out_geo_1 = self.lrelu(self.local_geo_1(x, lap_matrix2, True))
        # out_geo_2 = self.lrelu(self.local_geo_2(out_geo_1, lap_matrix2, True))
        # print("out_geo", out_geo_2.shape)
        out_concat = torch.cat((x, out_local_layer1, out_local_layer2), 2)
        # print("out_concat", out_concat.shape)
        # out_fused = self.fuse_linear(out_concat)
        # print("out_fused shape:", out_fused.shape)
        # 2. Meso-scale processing
        meso_input = self.meso_embed(x)
        coarsen_x1, coarsen_coor1, energy1 = self.meso_layer_1(meso_input)
        coarsen_x1 = self.lrelu(coarsen_x1)
        coarsen_x2, coarsen_coor2, energy2 = self.meso_layer_2(meso_input)
        coarsen_x2 = self.lrelu(coarsen_x2)

        # print("out_fused shape:", out_fused.shape)
        # print("coarsen_x1 shape:", coarsen_x1.shape)
        # print("coarsen_x2 shape:", coarsen_x2.shape)
        # Combine result
        # res_meso = torch.cat((out_concat, coarsen_x1, coarsen_x2), 1)
        # print("out_fused shape:", out_fused.shape)
        # print("coarsen_x1 shape:", coarsen_x1.shape)
        # print("coarsen_x2 shape:", coarsen_x2.shape)
        # Combine result
        res_meso = torch.cat((out_concat, coarsen_x1, coarsen_x2), 1)
        res_coor = torch.cat((self.coordinate, coarsen_coor1, coarsen_coor2), 0)
        # print("res_coor", res_coor.shape)
        # 3. 使用SpatialTransformer替换GlobalLayer
        # 输入: res_meso [batch_size, 71, 30], res_coor [71, 3]
        global_x1 = self.spatial_transformer(res_meso, res_coor)
        # print("global_x1 shape:", global_x1.shape)
        global_x1 = self.lrelu(global_x1)
        res_global = torch.cat((res_meso, global_x1), 2)
        # print("res_global", res_global.shape)
        # 4. Emotion recognition
        x = res_global.view(res_global.size(0), -1)
        # print("x", x.shape)
        x = self.lrelu(self.mlp0(x))
        x = self.dropout(x)
        x = self.lrelu(self.mlp1(x))
        x = self.bn(x)
        x = self.mlp2(x)

        return x, lap_matrix1, {
            "meso_energy1": energy1,
            "meso_energy2": energy2,

        }

    def visualize_J_and_h(self, epoch):
        """
        可视化 J 矩阵和 h 向量
        :param epoch: 当前 epoch，用于保存文件
        """
        J = self.J.cpu().detach().numpy()  # 获取 J 矩阵
        h = self.h.cpu().detach().numpy()  # 获取 h 向量

        # 绘制 J 矩阵
        plt.figure(figsize=(6, 5))
        sns.heatmap(J, cmap='Blues', annot=True, fmt='.2f', cbar=True)
        plt.title(f"J Matrix at Epoch {epoch}")
        plt.savefig(f"J_matrix_epoch_{epoch}.png")
        plt.close()

        # 绘制 h 向量
        plt.figure(figsize=(6, 5))
        plt.plot(h, marker='o', color='r', label='h values')
        plt.title(f"h Vector at Epoch {epoch}")
        plt.xlabel("Subgraph index")
        plt.ylabel("h value")
        plt.legend()
        plt.savefig(f"h_vector_epoch_{epoch}.png")
        plt.close()