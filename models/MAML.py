import torch
from torch import nn, optim
from models import Autoformer, DLinear, TimeLLM
import deepspeed


class MAML(nn.Module):
    def __init__(self, model, define_args, lr_inner=0.001, lr_outer=0.0001, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model = model
        self.lr_inner = lr_inner
        self.optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr_outer)
        self.criterion = nn.MSELoss()
        self.args = define_args

    def inner_update(self, x, y, t, i):
        inner_update_num = 3
        temp_model = TimeLLM.Model(self.args)
        temp_model.load_state_dict(self.model.state_dict())
        # trained_parameters = []
        # for index, p in enumerate(temp_model.parameters()):
        #     if p.requires_grad is True:
        #         print('requires_grad ', index, p.shape)
        #         trained_parameters.append(p)
        temp_model = temp_model.to(torch.bfloat16).to(x.device)

        # 获取模型的参数名称与参数值的映射
        model_state_dict = temp_model.state_dict()
        # 原始模型的可调参数
        named_parameters = {}
        # 原始模型全部参数
        updated_params = {}
        for index, name in enumerate(list(self.model.state_dict().keys())):
            # 520以后的才是可调参数，520通过打印层数查到
            if index >= 520:
                named_parameters[name] = self.model.state_dict()[name]
            updated_params[name] = self.model.state_dict()[name]

        # 进行内循环更新参数
        for _ in range(inner_update_num):
            loss = self.criterion(temp_model(x, y, t, i), y)
            parameters = filter(lambda p: p.requires_grad, temp_model.parameters())
            grads = torch.autograd.grad(loss, parameters, create_graph=True)

            # 打印梯度为None的张量对应的参数名称
            grads_check = []
            for i, grad in enumerate(grads):
                if grad is None:
                    param_name = list(model_state_dict.keys())[i + 520]
                    print(f"Gradient for parameter '{param_name}' is None")
                else:
                    grads_check.append(grad)

            # 更新参数
            for name, grad in zip(list(named_parameters.keys()), grads_check):
                updated_params[name] = updated_params[name] - self.lr_inner * grad
        return updated_params

    def forward(self, x, y, t, i, train=True):
        if train:
            updated_params = self.inner_update(x, y, t, i)
            self.model.load_state_dict(updated_params)
        return self.model(x, y, t, i)
