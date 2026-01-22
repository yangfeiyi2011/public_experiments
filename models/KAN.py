import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from scipy.interpolate import CubicSpline


class CubicSplineLayer(nn.Module):
    def __init__(self, num_knots, in_features):
        super(CubicSplineLayer, self).__init__()
        self.num_knots = num_knots
        self.in_features = in_features

        # 初始化控制点 (可学习参数)
        self.knots = nn.Parameter(torch.linspace(0, 1, num_knots))
        self.coefficients = nn.Parameter(torch.randn(num_knots, in_features))

    def forward(self, x):
        batch_size = x.shape[0]
        device = x.device

        # 计算插值结果
        x_expanded = x.unsqueeze(1).expand(-1, self.num_knots, -1)  # 扩展维度
        distances = torch.abs(x_expanded - self.knots.view(1, -1, 1).to(device))
        weights = torch.exp(-distances)  # 高斯型权重，平滑过渡
        weights = weights / weights.sum(dim=1, keepdim=True)  # 归一化

        spline_output = torch.sum(weights * self.coefficients.view(1, self.num_knots, -1).to(device), dim=1)
        return spline_output


class KANLayer(nn.Module):
    def __init__(self, in_features, out_features, hidden_units=16):
        super(KANLayer, self).__init__()
        self.linear = nn.Linear(in_features, hidden_units)
        self.kernel_attention = nn.Linear(hidden_units, out_features)
        self.activation = nn.ReLU()

    def forward(self, x):
        x = self.activation(self.linear(x))
        x = self.kernel_attention(x)
        return x


# class KANNetwork(nn.Module):
#     def __init__(self, input_dim=7, output_dim=1, hidden_units=16, num_knots=10):
#         super(KANNetwork, self).__init__()
#         self.spline_layer = CubicSplineLayer(num_knots, input_dim)
#         self.fc1 = nn.Linear(input_dim, hidden_units)
#         self.fc2 = nn.Linear(hidden_units, output_dim)
#         self.activation = nn.ReLU()
#
#     def forward(self, x):
#         x = self.spline_layer(x)  # C 样条转换
#         x = self.activation(self.fc1(x))
#         x = self.fc2(x)
#         return x

class KANNetwork(nn.Module):
    def __init__(self, input_dim=4, output_dim=3, hidden_units=16):
        super(KANNetwork, self).__init__()
        self.kan1 = KANLayer(input_dim, hidden_units, hidden_units)
        self.kan2 = KANLayer(hidden_units, output_dim, hidden_units)

    def forward(self, x):
        x = self.kan1(x)
        x = self.kan2(x)
        return x
