import torch
import torch.nn as nn
import torch.optim as optim
from layers.StandardNorm import Normalize


# 定义 CNN+LSTM 模型
class CNN_LSTM(nn.Module):
    def __init__(self, input_dim=4, hidden_dim=64, output_dim=1, cnn_filters=32, lstm_layers=1, pred_len=16):
        super(CNN_LSTM, self).__init__()
        self.pred_len = pred_len

        self.normalize_layers_input = Normalize(input_dim, affine=False)
        self.normalize_layers_output = Normalize(1, affine=False)

        # 1D CNN 层
        self.conv1 = nn.Conv1d(in_channels=input_dim, out_channels=cnn_filters, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(in_channels=cnn_filters, out_channels=cnn_filters, kernel_size=3, padding=1)
        self.relu = nn.ReLU()

        # LSTM 层
        self.lstm = nn.LSTM(input_size=cnn_filters, hidden_size=hidden_dim, num_layers=lstm_layers, batch_first=True)

        self.dropout = nn.Dropout(0.2)

        # 全连接层
        self.fc = nn.Linear(hidden_dim, pred_len * output_dim)  # 输出 16 个步长，每步 1 维

    def forward(self, x, y):
        x = self.normalize_layers_input(x, 'norm')
        output = self.normalize_layers_output(y, 'norm')
        # CNN 处理 (batch, 64, 4) → (batch, 4, 64)
        x = x.permute(0, 2, 1)  # 调整维度以适配 Conv1d
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))

        # 变回 LSTM 需要的输入格式 (batch, 64, features)
        x = x.permute(0, 2, 1)

        # LSTM 处理
        _, (h_n, _) = self.lstm(x)  # 取最终 LSTM 隐状态作为特征

        # 经过全连接层，输出 (batch, 16*1)
        x = self.fc(h_n[-1])  # 取最后一层的隐藏状态
        x = self.dropout(x)
        x = x.view(-1, self.pred_len, 1)  # 调整输出形状 (batch, 16, 1)
        x = self.normalize_layers_output(x, 'denorm')

        return x
