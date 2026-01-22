import torch.nn as nn
from layers.StandardNorm import Normalize


# 构造数据集

# 定义LSTM模型
class MultLSTMModel(nn.Module):
    def __init__(self, input_size=4, hidden_size=64, num_layers=10, dropout_prob=0.2):
        super(MultLSTMModel, self).__init__()
        self.normalize_layers_input = Normalize(input_size, affine=False)
        self.normalize_layers_output = Normalize(1, affine=False)
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        # self.dropout = nn.Dropout(dropout_prob)
        # self.fc = nn.Linear(hidden_size, 1) # 全连接层
        self.fc = nn.Linear(hidden_size, 16 * 1)  # 预测未来 16 个步长，每步 1 维


    def forward(self, x, y):
        x = self.normalize_layers_input(x, 'norm')
        output = self.normalize_layers_output(y, 'norm')
        # self.lstm = self.lstm.to(x.dtype)
        # self.fc = self.fc.to(x.dtype)
        # out, _ = self.lstm(x)
        # out = self.dropout(out)
        # out = self.fc(out)
        # out = self.normalize_layers_output(out, 'denorm')
        # LSTM 处理
        _, (h_n, _) = self.lstm(x)  # 取最终 LSTM 隐状态 h_n
        # x = self.dropout(h_n[-1])  # 取最后一层 LSTM 的隐藏状态，并施加 Dropout
        x = h_n[-1]  # 取最后一层 LSTM 的隐藏状态

        # 经过全连接层
        x = self.fc(x)

        # 调整输出形状 (batch, 16, 1)
        x = x.view(-1, 16, 1)
        x = self.normalize_layers_output(x, 'denorm')
        return x
