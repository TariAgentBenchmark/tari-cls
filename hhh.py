import torch
import torch.nn as nn
from layer_PGCN import LocalLayer, MesoLayer, SpatialTransformer
from utils import normalize_adj


class PGCN(nn.Module):
    def __init__(self, args, local_adj, coor):
        super(PGCN, self).__init__()

        self.args = args
        self.nclass = args.n_class
        self.dropout_rate = args.dropout
        self.l_relu = args.lr
        self.adj = local_adj
        self.coordinate = coor

        # Local GCN layers
        self.local_gcn_1 = LocalLayer(args.in_feature, 10, True)
        self.local_gcn_2 = LocalLayer(10, 15, True)

        # Meso layers
        self.meso_embed = nn.Linear(5, 30)
        self.meso_layer_1 = MesoLayer(subgraph_num=7, num_heads=6,
                                      coordinate=self.coordinate,
                                      trainable_vector=torch.randn(78))
        self.meso_layer_2 = MesoLayer(subgraph_num=2, num_heads=6,
                                      coordinate=self.coordinate,
                                      trainable_vector=torch.randn(54))
        self.meso_dropout = nn.Dropout(0.2)

        # 替换GlobalLayer为SpatialTransformer
        self.spatial_transformer = SpatialTransformer(d_model=30,
                                                      num_heads=5,
                                                      dim_feedforward=128)

        # MLP classifier
        self.mlp0 = nn.Linear(71 * 70, 2048)
        self.mlp1 = nn.Linear(2048, 1024)
        self.mlp2 = nn.Linear(1024, self.nclass)

        # Common modules
        self.bn = nn.BatchNorm1d(1024)
        self.lrelu = nn.LeakyReLU(self.l_relu)
        self.dropout = nn.Dropout(self.dropout_rate)

    def forward(self, x):
        # 1. Local GCN processing
        # 注：normalize_adj需要根据实际情况实现
        lap_matrix = normalize_adj(self.adj)
        local_x1 = self.lrelu(self.local_gcn_1(x, lap_matrix, True))
        local_x2 = self.lrelu(self.local_gcn_2(local_x1, lap_matrix, True))
        res_local = torch.cat((x, local_x1, local_x2), 2)

        # 2. Meso-scale processing
        meso_input = self.meso_embed(x)
        coarsen_x1, coarsen_coor1, energy1 = self.meso_layer_1(meso_input)
        coarsen_x1 = self.lrelu(coarsen_x1)
        coarsen_x2, coarsen_coor2, energy2 = self.meso_layer_2(meso_input)
        coarsen_x2 = self.lrelu(coarsen_x2)

        # Combine results
        res_meso = torch.cat((res_local, coarsen_x1, coarsen_x2), 1)
        res_coor = torch.cat((self.coordinate, coarsen_coor1, coarsen_coor2), 0)

        # 3. 使用SpatialTransformer替换GlobalLayer
        # 输入: res_meso [batch_size, 71, 30], res_coor [71, 3]
        global_x1 = self.spatial_transformer(res_meso, res_coor)
        global_x1 = self.lrelu(global_x1)
        res_global = torch.cat((res_meso, global_x1), 2)

        # 4. Emotion recognition
        x = res_global.view(res_global.size(0), -1)
        x = self.lrelu(self.mlp0(x))
        x = self.dropout(x)
        x = self.lrelu(self.mlp1(x))
        x = self.bn(x)
        x = self.mlp2(x)

        return x, lap_matrix, {"meso_energy1": energy1, "meso_energy2": energy2}
