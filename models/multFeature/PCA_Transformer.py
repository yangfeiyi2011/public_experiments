import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.decomposition import PCA
from layers.StandardNorm import Normalize


# 定义 Transformer 模型
class TransformerModel(nn.Module):
    def __init__(self, input_dim, d_model=64, num_heads=4, num_layers=2, dim_feedforward=128, dropout=0.3, pred_len=16):
        super(TransformerModel, self).__init__()
        self.pred_len = pred_len
        if num_heads is None:
            num_heads = max(1, d_model // pred_len)  # 让 num_heads 是 d_model 的因子
        num_heads = min(num_heads, d_model)  # 避免 num_heads > d_model
        assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除！"

        self.normalize_layers_input = Normalize(input_dim, affine=False)
        self.normalize_layers_output = Normalize(1, affine=False)

        self.embedding = nn.Linear(input_dim, d_model)  # 线性映射到 Transformer 维度
        self.positional_encoding = nn.Parameter(torch.zeros(1, pred_len*4, d_model))  # 位置编码

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.fc = nn.Linear(d_model, pred_len)  # 预测 16 个时间步的 1 维输出

    def forward(self, x, y):
        x = self.normalize_layers_input(x, 'norm')
        output = self.normalize_layers_output(y, 'norm')
        x = self.embedding(x) + self.positional_encoding[:, :x.size(1), :]
        x = self.transformer_encoder(x)
        x = x[:, -1, :]  # 取最后一个时间步的表示
        x = self.fc(x)  # 预测未来 16 个时间步
        x = self.normalize_layers_output(x, 'denorm')
        return x.view(-1, self.pred_len, 1)


def objective_Transformer(d_model, pca_dim, X, Y):
    d_model = int(d_model[0])  # 取整数
    d_model = max(16, d_model - (d_model % 4))  # 让 d_model 变成 4 的倍数（假设 num_heads=4）

    model = TransformerModel(input_dim=pca_dim, d_model=d_model)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    train_size = int(0.8 * len(X))
    X_train, X_val = X[:train_size], X[train_size:]
    Y_train, Y_val = Y[:train_size, -16:, :], Y[train_size:, -16:, :]  # 取最后 16 个步长

    X_train, X_val = torch.tensor(X_train, dtype=torch.float32), torch.tensor(X_val, dtype=torch.float32)
    Y_train, Y_val = torch.tensor(Y_train, dtype=torch.float32), torch.tensor(Y_val, dtype=torch.float32)

    for epoch in range(5):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train)  # (batch, 16, 1)
        loss = criterion(outputs, Y_train)  # Y_train 也是 (batch, 16, 1)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        val_loss = criterion(model(X_val), Y_val).item()

    return val_loss  # 返回验证集 MSE 作为优化目标


from functools import partial


# GWO 代码（同前面的实现）
class GWO_Transformer:
    def __init__(self, obj_func, dim, search_range, num_wolves=5, max_iter=20):
        self.obj_func = obj_func
        self.dim = dim
        self.search_range = search_range
        self.num_wolves = num_wolves
        self.max_iter = max_iter

    def optimize(self):
        alpha, beta, delta = None, None, None
        wolves = np.random.uniform(self.search_range[0], self.search_range[1], (self.num_wolves, self.dim))

        for _ in range(self.max_iter):
            fitness = np.array([self.obj_func(w) for w in wolves])
            sorted_indices = np.argsort(fitness)

            alpha, beta, delta = wolves[sorted_indices[:3]]
            a = 2 - 2 * (_ / self.max_iter)

            for i in range(self.num_wolves):
                for j in range(self.dim):
                    A1, A2, A3 = a * (2 * np.random.rand() - 1), a * (2 * np.random.rand() - 1), a * (
                                2 * np.random.rand() - 1)
                    C1, C2, C3 = 2 * np.random.rand(), 2 * np.random.rand(), 2 * np.random.rand()

                    D_alpha = abs(C1 * alpha[j] - wolves[i][j])
                    D_beta = abs(C2 * beta[j] - wolves[i][j])
                    D_delta = abs(C3 * delta[j] - wolves[i][j])

                    X1 = alpha[j] - A1 * D_alpha
                    X2 = beta[j] - A2 * D_beta
                    X3 = delta[j] - A3 * D_delta

                    wolves[i][j] = np.clip((X1 + X2 + X3) / 3, self.search_range[0], self.search_range[1])

        return int(alpha[0])

# 生成示例数据
