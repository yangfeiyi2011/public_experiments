import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv


class GNNFusionModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(GNNFusionModel, self).__init__()
        # 图卷积层
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, output_dim)

    def forward(self, x, edge_index):
        """
        x: 节点特征 (num_nodes, input_dim)
        edge_index: 图的边 (2, num_edges)
        """
        x = self.conv1(x, edge_index)  # 第一层图卷积
        x = torch.relu(x)
        x = self.conv2(x, edge_index)  # 第二层图卷积
        return x
