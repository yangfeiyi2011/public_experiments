import torch
import torch.nn as nn
import gpytorch

class ExactGPModel(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood):
        super(ExactGPModel, self).__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RBFKernel()
        )

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)
#
# # 模拟数据
# torch.manual_seed(42)
# train_x = torch.linspace(0, 15, 16).unsqueeze(-1)  # 时间步长
# train_y = torch.sin(train_x).squeeze()  # 示例目标函数
#
# # 定义似然函数和GP模型
# likelihood = gpytorch.likelihoods.GaussianLikelihood()
# model = ExactGPModel(train_x, train_y, likelihood)
#
# # 训练
# model.train()
# likelihood.train()
#
# # 使用Adam优化器
# optimizer = torch.optim.Adam([
#     {'params': model.parameters()},
# ], lr=0.1)
#
# # 损失函数
# mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
#
# training_iter = 50
# for i in range(training_iter):
#     optimizer.zero_grad()
#     output = model(train_x)
#     loss = -mll(output, train_y)
#     loss.backward()
#     print(f"Iter {i + 1}/{training_iter} - Loss: {loss.item()}")
#     optimizer.step()
#
# # 推理模式
# model.eval()
# likelihood.eval()
#
# # 预测第17个点
# test_x = torch.tensor([[16.0]])  # 第17个时间点
# with torch.no_grad(), gpytorch.settings.fast_pred_var():
#     observed_pred = likelihood(model(test_x))
#     mean = observed_pred.mean
#     lower, upper = observed_pred.confidence_region()
#
# print(f"Predicted value at x=17: {mean.item():.4f}")
# print(f"Confidence interval: [{lower.item():.4f}, {upper.item():.4f}]")