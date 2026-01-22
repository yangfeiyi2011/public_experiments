import torch
import torch.nn as nn
from layers.StandardNorm import Normalize
from models.GNN import GNNFusionModel


# 构造数据集

# 定义LSTM模型
class LSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=50, num_layers=10, dropout_prob=0.2):
        super(LSTMModel, self).__init__()
        self.normalize_layers_input = Normalize(input_size, affine=True)
        # self.normalize_layers_output = Normalize(1, affine=True)
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.dropout = nn.Dropout(dropout_prob)
        # GNN 融合
        # self.gnn = GNNFusionModel(1, 512, 1)
        self.fc = nn.Linear(50, 1)

    def forward(self, origin, a, b, x):
        x = self.normalize_layers_input(origin, 'norm')
        # output = self.normalize_layers_output(origin[:,:,2:], 'norm')
        # x shape: (batch_size, seq_length, input_size)
        self.lstm = self.lstm.to(x.dtype)
        self.fc = self.fc.to(x.dtype)
        # self.gnn = self.gnn.to(x.dtype)
        out, _ = self.lstm(x)
        out = self.dropout(out)

        # 边的定义（完全图）
        edge_index = torch.tensor([[0, 0, 1, 1, 2, 2],  # 从节点
                                   [1, 2, 0, 2, 0, 1]], dtype=torch.long)  # 到节点
        # edge_index 表示节点间的连接关系
        batch, consequence, nodes = out.shape
        # out = out.reshape(batch*consequence, nodes, 1)
        # out = self.gnn(out, edge_index.to(x.device))
        # out = out.view(batch, consequence, nodes)
        out = self.fc(out)
        out = self.normalize_layers_input(out, 'denorm')
        return out[:, -1:, :]
