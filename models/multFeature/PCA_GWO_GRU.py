import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.decomposition import PCA
from layers.StandardNorm import Normalize

# GWO（灰狼优化算法）用于搜索最优 hidden_dim
class GWO:
    def __init__(self, obj_func, dim, search_range, num_wolves=5, max_iter=20):
        self.obj_func = obj_func  # 目标函数（用于优化）
        self.dim = dim  # 维度（GRU 的 hidden_dim）
        self.search_range = search_range  # 搜索范围
        self.num_wolves = num_wolves  # 灰狼数量
        self.max_iter = max_iter  # 迭代次数

    def optimize(self):
        alpha, beta, delta = None, None, None  # 记录最优解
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

        return int(alpha[0])  # 取最优的 hidden_dim


# 定义 GRU 模型
class GRU_Model(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, gru_layers=1, dropout_rate=0.3, pred_len=16):
        super(GRU_Model, self).__init__()
        self.pred_len = pred_len
        self.normalize_layers_input = Normalize(input_dim, affine=False)
        self.normalize_layers_output = Normalize(1, affine=False)

        self.gru = nn.GRU(input_size=input_dim, hidden_size=hidden_dim, num_layers=gru_layers,
                          batch_first=True, dropout=dropout_rate if gru_layers > 1 else 0.0)

        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(hidden_dim, pred_len * output_dim)

    def forward(self, x, y):
        x = self.normalize_layers_input(x, 'norm')
        output = self.normalize_layers_output(y, 'norm')
        _, h_n = self.gru(x)
        x = self.dropout(h_n[-1])
        x = self.fc(x)
        x = self.normalize_layers_output(x, 'denorm')
        return x.view(-1, self.pred_len, 1)


# 目标函数（GWO 用于优化 hidden_dim）
def objective(hidden_dim, pca_dim, X_sample, Y_sample, pred_len):
    hidden_dim = int(hidden_dim[0])  # 取整数
    model = GRU_Model(input_dim=pca_dim, hidden_dim=hidden_dim, output_dim=1, pred_len=pred_len)

    # 选择损失函数
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # 划分训练集 & 验证集
    train_size = int(0.8 * len(X_sample))
    X_train, X_val = X_sample[:train_size], X_sample[train_size:]
    Y_train, Y_val = Y_sample[:train_size], Y_sample[train_size:]

    # 构造数据加载器
    train_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.tensor(X_train, dtype=torch.float32),
                                       torch.tensor(Y_train, dtype=torch.float32)),
        batch_size=32, shuffle=True
    )

    val_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.tensor(X_val, dtype=torch.float32),
                                       torch.tensor(Y_val, dtype=torch.float32)),
        batch_size=32, shuffle=False
    )

    # 训练 5 轮（可以调整）
    for epoch in range(5):
        model.train()
        for X_batch, Y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch, Y_batch)
            loss = criterion(outputs, Y_batch)
            loss.backward()
            optimizer.step()

    # 计算验证集上的 MSE 作为评估指标
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for X_batch, Y_batch in val_loader:
            outputs = model(X_batch, Y_batch)
            val_loss += criterion(outputs, Y_batch).item()

    return val_loss / len(val_loader)  # 取平均损失作为优化目标
#
# # 数据准备
# X_sample = np.random.rand(1000, 64, 4)
# Y_sample = X_sample[:, -16:, [0]]  # 取最后 16 个时间步的第 1 维度作为目标
#
# # PCA 降维（从 4 维降到 2 维）
# pca_dim = 2
# pca = PCA(n_components=pca_dim)
# X_sample = X_sample.reshape(-1, 4)  # 变成 (64000, 4)
# X_sample = pca.fit_transform(X_sample)
# X_sample = X_sample.reshape(1000, 64, pca_dim)  # 变回 (1000, 64, pca_dim)
#
# # 运行 GWO 选择最优 hidden_dim
# gwo = GWO(obj_func=objective, dim=1, search_range=(16, 128))
# optimal_hidden_dim = gwo.optimize()
# print(f"优化后的最佳 hidden_dim: {optimal_hidden_dim}")
#
# # 训练 GRU
# model = GRU_Model(input_dim=pca_dim, hidden_dim=optimal_hidden_dim, output_dim=1)
# criterion = nn.MSELoss()
# optimizer = optim.Adam(model.parameters(), lr=0.001)
#
# # 转换数据为 Tensor
# X_tensor = torch.tensor(X_sample, dtype=torch.float32)
# Y_tensor = torch.tensor(Y_sample, dtype=torch.float32)
#
# # 训练
# num_epochs = 10
# dataset = torch.utils.data.TensorDataset(X_tensor, Y_tensor)
# dataloader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)
#
# for epoch in range(num_epochs):
#     for X_batch, Y_batch in dataloader:
#         optimizer.zero_grad()
#         outputs = model(X_batch)
#         loss = criterion(outputs, Y_batch)
#         loss.backward()
#         optimizer.step()
#
#     print(f"Epoch [{epoch + 1}/{num_epochs}], Loss: {loss.item():.4f}")