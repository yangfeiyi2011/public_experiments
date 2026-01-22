import argparse
import logging

import torch
from accelerate import Accelerator, DeepSpeedPlugin
from accelerate import DistributedDataParallelKwargs
from matplotlib import pyplot as plt
from torch import nn, optim
from torch.optim import lr_scheduler
from tqdm import tqdm
from transformers import TrainingArguments, Trainer
import deepspeed
# import higher

from data_provider.prepare_rul_data import RulHandler
from models import (Autoformer, DLinear, TimeLLM, LSTM, GPR, Transformer)
from models.MAML import MAML

from data_provider.data_factory import data_provider, data_provider_KAN
import time
import random
import numpy as np
import os
import csv
import pickle
import torch.distributed as dist
import torch.multiprocessing as mp
import gpytorch
from models.kan.MultKAN import *
from models.multFeature.LSTM import MultLSTMModel
from models.multFeature.CNN_LSTM import CNN_LSTM
from models.multFeature.PCA_GWO_GRU import GWO, GRU_Model, objective
from models.multFeature.PCA_Transformer import TransformerModel, GWO_Transformer, objective_Transformer
from sklearn.decomposition import PCA
from models.KAN import *
from torch.utils.data import DataLoader, TensorDataset

# os.environ['CUDA_VISIBLE_DEVICES'] = "1,0"
# print("torch.cuda.device_count() {}".format(torch.cuda.device_count()))

os.environ['MASTER_ADDR'] = 'localhost'
os.environ['MASTER_PORT'] = '29601'
os.environ['TORCH_CPP_LOG_LEVEL'] = 'INFO'
os.environ['TORCH_DISTRIBUTED_DEBUG'] = 'DETAIL'
os.environ['CURL_CA_BUNDLE'] = ''
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["DS_SKIP_CUDA_CHECK"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
print("==========start==========")
from utils.tools import del_files, EarlyStopping, adjust_learning_rate, vali, load_content, plot_and_save

parser = argparse.ArgumentParser(description='Time-LLM')

fix_seed = 2021
random.seed(fix_seed)
torch.manual_seed(fix_seed)
np.random.seed(fix_seed)

# basic config
parser.add_argument('--task_name', type=str, required=True, default='long_term_forecast',
                    help='task name, options:[long_term_forecast, short_term_forecast, imputation, classification, anomaly_detection]')
parser.add_argument('--is_training', type=int, required=True, default=1, help='status')
parser.add_argument('--model_id', type=str, required=True, default='test', help='model id')
parser.add_argument('--model_comment', type=str, required=True, default='none', help='prefix when saving test results')
parser.add_argument('--model', type=str, required=True, default='Autoformer',
                    help='model name, options: [Autoformer, DLinear]')
parser.add_argument('--seed', type=int, default=2021, help='random seed')

# data loader
parser.add_argument('--data', type=str, required=True, default='ETTm1', help='dataset type')
parser.add_argument('--root_path', type=str, default='./dataset', help='root path of the data file')
parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='data file')
parser.add_argument('--features', type=str, default='M',
                    help='forecasting task, options:[M, S, MS]; '
                         'M:multivariate predict multivariate, S: univariate predict univariate, '
                         'MS:multivariate predict univariate')
parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
parser.add_argument('--loader', type=str, default='modal', help='dataset type')
parser.add_argument('--freq', type=str, default='h',
                    help='freq for time features encoding, '
                         'options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], '
                         'you can also use more detailed freq like 15min or 3h')
parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')
parser.add_argument('--resume_from_checkpoint', type=str, default='./checkpoints/', help='resume from checkpoint')

# forecasting task
parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
parser.add_argument('--label_len', type=int, default=48, help='start token length')
parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')
parser.add_argument('--seasonal_patterns', type=str, default='Monthly', help='subset for M4')

# model define
parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
parser.add_argument('--c_out', type=int, default=7, help='output size')
parser.add_argument('--d_model', type=int, default=1024, help='dimension of model')
parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
parser.add_argument('--d_ff', type=int, default=32, help='dimension of fcn')
parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
parser.add_argument('--factor', type=int, default=1, help='attn factor')
parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
parser.add_argument('--embed', type=str, default='timeF',
                    help='time features encoding, options:[timeF, fixed, learned]')
parser.add_argument('--activation', type=str, default='gelu', help='activation')
parser.add_argument('--output_attention', action='store_true', help='whether to output attention in encoder')
parser.add_argument('--patch_len', type=int, default=16, help='patch length')
parser.add_argument('--stride', type=int, default=8, help='stride')
parser.add_argument('--prompt_domain', type=int, default=0, help='')
parser.add_argument('--llm_model', type=str, default='LLAMA', help='LLM model')  # LLAMA, GPT2, BERT
parser.add_argument('--llm_dim', type=int, default='4096',
                    help='LLM model dimension')  # LLama7b:4096; GPT2-small:768; BERT-base:768

# optimization
parser.add_argument('--num_workers', type=int, default=10, help='data loader num workers')
parser.add_argument('--itr', type=int, default=1, help='experiments times')
parser.add_argument('--train_epochs', type=int, default=10, help='train epochs')
parser.add_argument('--align_epochs', type=int, default=10, help='alignment epochs')
parser.add_argument('--batch_size', type=int, default=32, help='batch size of train input data')
parser.add_argument('--eval_batch_size', type=int, default=8, help='batch size of model evaluation')
parser.add_argument('--patience', type=int, default=10, help='early stopping patience')
parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate')
parser.add_argument('--des', type=str, default='test', help='exp description')
parser.add_argument('--loss', type=str, default='MSE', help='loss function')
parser.add_argument('--lradj', type=str, default='type1', help='adjust learning rate')
parser.add_argument('--pct_start', type=float, default=0.2, help='pct_start')
parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)
parser.add_argument('--llm_layers', type=int, default=6)
parser.add_argument('--percent', type=int, default=100)
parser.add_argument("--local_rank", type=int)
# Include DeepSpeed configuration arguments.
parser = deepspeed.add_config_arguments(parser)
args = parser.parse_args()

# torch.cuda.set_device(args.local_rank)  # before your code runs
local_rank = args.local_rank
# ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
# deepspeed_plugin = DeepSpeedPlugin(hf_ds_config='./ds_config_zero2.json')
# accelerator = Accelerator(kwargs_handlers=[ddp_kwargs], deepspeed_plugin=deepspeed_plugin)

# 创建一个日志记录器
logger = logging.getLogger('my_logger')
logger.setLevel(logging.INFO)

# 创建一个处理器，将日志消息输出到控制台
handler = logging.StreamHandler()
handler.setLevel(logging.INFO)

# 创建一个格式化器，定义日志消息的格式
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

# 将格式化器添加到处理器
handler.setFormatter(formatter)

# 将处理器添加到日志记录器
logger.addHandler(handler)

# 记录一条INFO级别的消息
logger.info('This is an info message')


def collect(e, kan, res):
    res['test_loss'].append(e['test_loss'])
    res['c'].append(e['n_edge'])
    res['G'].append(e['n_grid'])
    res['id'].append(f'{kan.round}.{kan.state_id}')
    return res


def loss_with_l1(output, target, model, lambda_l1=1e-5):
    mse_loss = nn.MSELoss()(output, target)
    l1_loss = 0.0
    for param in model.parameters():
        l1_loss += torch.sum(torch.abs(param))
    return mse_loss + lambda_l1 * l1_loss


for ii in range(args.itr):
    # setting record of experiments
    setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_fc{}_eb{}_{}_{}'.format(
        args.task_name,
        args.model_id,
        args.model,
        args.data,
        args.features,
        args.seq_len,
        args.label_len,
        args.pred_len,
        args.d_model,
        args.n_heads,
        args.e_layers,
        args.d_layers,
        args.d_ff,
        args.factor,
        args.embed,
        args.des, ii)
    train_data, train_loader = data_provider(args, 'train')
    test_data, test_loader = data_provider(args, 'test')

    # vali_data, vali_loader = data_provider(args, 'val')
    # test_data, test_loader = data_provider(args, 'test')

    # _, only_test_loader = data_provider(args, 'test')

    args.content = load_content(args)

    path = os.path.join(args.checkpoints,
                        setting + '-' + args.model_comment)  # unique checkpoint saving path
    if not os.path.exists(path) and local_rank == 0:
        os.makedirs(path)

    if args.model == 'Autoformer':
        model = Autoformer.Model(args).float()
    elif args.model == 'DLinear':
        model = DLinear.Model(args).float()
    elif args.model == 'LSTM':
        model = LSTM.LSTMModel().float()
    elif args.model == 'GPR':
        likelihood = gpytorch.likelihoods.GaussianLikelihood()
        (B, T, N) = train_data.data_x.shape
        train_x = torch.tensor(train_data.data_x.reshape(B, T))
        train_y = torch.tensor(train_data.data_y[:, -1, :].reshape(B))
        (B, T, N) = test_data.data_x.shape
        test_x = torch.tensor(test_data.data_x.reshape(B, T))
        test_y = torch.tensor(test_data.data_y[:, -1, :].reshape(B))

        model = GPR.ExactGPModel(train_x, train_y, likelihood)
        # 损失函数
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
        # 训练
        model.train()
        likelihood.train()
        # 优化器
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)

        # 训练模型
        training_iter = 500
        for i in range(training_iter):
            optimizer.zero_grad()
            # 前向传播
            output = model(train_x)
            # 计算负对数边际似然损失
            loss = -mll(output, train_y)
            loss.backward()
            optimizer.step()
            scheduler.step()  # 调整学习率
            print(f"Iter {i + 1}/{training_iter} - Loss: {loss.item():.4f} - LR: {scheduler.get_last_lr()[0]:.5f}")

            # 提前停止条件
            if i > 10 and abs(previous_loss - loss.item()) < 1e-5:
                print("Early stopping...")
                break
            previous_loss = loss.item()

        # 切换到评估模式
        model.eval()
        likelihood.eval()

        # 预测
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            observed_pred = likelihood(model(test_x))
            mean = observed_pred.mean
            lower, upper = observed_pred.confidence_region()

        # 输出预测结果
        # print(f"Test Mean: {mean}")
        criterion = nn.MSELoss()
        mae_metric = nn.L1Loss()
        mse_loss = criterion(mean, test_y).item()
        mae_loss = mae_metric(mean, test_y).item()
        # 计算RMSE
        rmse = np.sqrt(mse_loss)

        logger.info('mse:{}, mae:{}, rmse:{}'.format(mse_loss, mae_loss, rmse))
        np.savetxt('results/CALCE/CS2_38' + args.model + 'pred.csv', np.column_stack((train_data.pre_index, mean[:])),
                   delimiter=',')
        true_index = np.arange(len(train_data.origin_capacity))
        np.savetxt('results/CALCE/CS2_38' + args.model + 'true.csv',
                   np.column_stack((true_index, train_data.origin_capacity)), delimiter=',')
        # print(f"Confidence Interval: [{lower}, {upper}]")
        exit(0)
    elif args.model == 'Transformer':
        model = Transformer.Transformer(args.enc_in, args.dec_in, args.c_out, args.seq_len, 15, 1, 1024, 2,
                                        2, 1, 128, 0.1, 'a', 'leaky_relu',
                                        False, None).float()
    else:
        model = TimeLLM.Model(args).float()

    

    '''
    多特征预测，预测步长16步，数据集CALCE
    '''
    '''

    def standardize(data, mean=None, std=None):
        if mean is None or std is None:
            mean = data.mean(dim=0, keepdim=True)
            std = data.std(dim=0, keepdim=True)
        return (data - mean) / (std + 1e-8), mean, std


    def denormalize(normalized_data, mean, std):
        return normalized_data * std + mean
    # 对比方法：LSTM、CNN-LSTM、GRU、PCA-GWO-GRU
    # 加载数据
    battery_name = 'CS2_35'

    all_data = data_provider_KAN(args, train_name=battery_name, test_name=battery_name,flag='all')
    train_input_standardize, _, _ = standardize(all_data['train_input'])
    train_label_standardize, train_mean, train_std = standardize(all_data['train_label'].reshape((-1,1)))
    test_input_standardize, _, _ = standardize(all_data['test_input'])
    test_label_standardize, test_mean, test_std = standardize(all_data['test_label'].reshape((-1,1)))
    train_input = all_data['train_input']
    test_input = all_data['test_input']


    # 对比方法训练
    model_name = 'PCA-GWO-GRU'
    if model_name == 'PCA-GWO-GRU':
        # PCA-GWO-GRU数据加载
        # PCA 降维（从 4 维降到 2 维）
        pca_dim = 2
        pca = PCA(n_components=pca_dim)
        X_train_input = all_data['train_input'].reshape(-1, 4)  # 变成 (64000, 4)
        X_train_input = pca.fit_transform(X_train_input)
        X_test_input = all_data['test_input'].reshape(-1, 4)  # 变成 (64000, 4)
        X_test_input = pca.transform(X_test_input)
        train_input = X_train_input.reshape(-1, args.seq_len, pca_dim)  # 变回 (-1, 64, pca_dim)
        test_input = X_test_input.reshape(-1, args.seq_len, pca_dim)  # 变回 (-1, 64, pca_dim)
        train_input, test_input = torch.tensor(train_input, dtype=torch.float32), torch.tensor(test_input, dtype=torch.float32)

        train_label = all_data['train_label'][:, -args.pred_len: ,:]
        # 运行 GWO 选择最优 hidden_dim
        gwo = GWO(obj_func=lambda h: objective(h, pca_dim, train_input, train_label, args.pred_len), dim=1, search_range=(16, 128))
        optimal_hidden_dim = gwo.optimize()
        # optimal_hidden_dim = 43
        print(f"优化后的最佳 hidden_dim: {optimal_hidden_dim}")
        contrast_model = GRU_Model(input_dim=pca_dim, hidden_dim=optimal_hidden_dim, output_dim=1,pred_len=args.pred_len)
    elif model_name == 'LSTM':
        contrast_model = MultLSTMModel().float()
    elif model_name == 'CNN-LSTM':
        contrast_model = CNN_LSTM(pred_len=args.pred_len).float()
    elif model_name == 'PCA-GRU':
        pca_dim = 2
        pca = PCA(n_components=pca_dim)
        X_train_input = all_data['train_input'].reshape(-1, 4)  # 变成 (64000, 4)
        X_train_input = pca.fit_transform(X_train_input)
        X_test_input = all_data['test_input'].reshape(-1, 4)  # 变成 (64000, 4)
        X_test_input = pca.transform(X_test_input)
        train_input = X_train_input.reshape(-1, 64, pca_dim)  # 变回 (-1, 64, pca_dim)
        test_input = X_test_input.reshape(-1, 64, pca_dim)  # 变回 (-1, 64, pca_dim)
        train_input, test_input = torch.tensor(train_input, dtype=torch.float32), torch.tensor(test_input,
                                                                                               dtype=torch.float32)
        contrast_model = GRU_Model(input_dim=pca_dim, hidden_dim=128, output_dim=1)
    elif model_name == 'PCA-GWO-Transformer':
        from functools import partial
        # PCA-GWO-GRU数据加载
        # PCA 降维（从 4 维降到 2 维）
        pca_dim = 2
        pca = PCA(n_components=pca_dim)
        X_train_input = all_data['train_input'].reshape(-1, 4)  # 变成 (64000, 4)
        X_train_input = pca.fit_transform(X_train_input)
        X_test_input = all_data['test_input'].reshape(-1, 4)  # 变成 (64000, 4)
        X_test_input = pca.transform(X_test_input)
        train_input = X_train_input.reshape(-1, args.seq_len, pca_dim)  # 变回 (-1, 64, pca_dim)
        test_input = X_test_input.reshape(-1, args.seq_len, pca_dim)  # 变回 (-1, 64, pca_dim)
        train_input, test_input = torch.tensor(train_input, dtype=torch.float32), torch.tensor(test_input, dtype=torch.float32)

        train_label = all_data['train_label'][:, -args.pred_len:,:]
        # 运行 GWO 选择最优 hidden_dim
        # gwo = GWO_Transformer(obj_func=partial(objective_Transformer,pca_dim=pca_dim, X=train_input,
        #                                        Y=train_label), dim=1, search_range=(16, 128))
        # optimal_d_model = gwo.optimize()
        optimal_d_model = 84
        # print(f"优化后的最佳 hidden_dim: {optimal_d_model}")
        contrast_model = TransformerModel(input_dim=pca_dim, d_model=optimal_d_model, pred_len=args.pred_len)
    else:
        contrast_model = None
        print("请输入正确的对比模型名称")
        exit(0)

    contrast_train_dataset = TensorDataset(train_input.to(torch.float32),
                                           all_data['train_label'].to(torch.float32),
                                           all_data['train_cycle_x'].to(torch.float32),
                                           all_data['train_cycle_y'].to(torch.float32))
    contrast_test_dataset = TensorDataset(test_input.to(torch.float32),
                                          all_data['test_label'].to(torch.float32),
                                          all_data['test_cycle_x'].to(torch.float32),
                                          all_data['test_cycle_y'].to(torch.float32))
    contrast_train_dataloader = DataLoader(contrast_train_dataset, batch_size=args.batch_size, shuffle=True)
    contrast_test_dataloader = DataLoader(contrast_test_dataset, batch_size=args.batch_size, shuffle=False)
    # 定义优化器
    optimizer = torch.optim.Adam(contrast_model.parameters(), lr=0.001)
    for epoch in range(args.train_epochs):
        for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in tqdm(enumerate(contrast_train_dataloader)):
            optimizer.zero_grad()
            outputs = contrast_model(batch_x, batch_y)
            # outputs = denormalize(outputs, train_mean, train_std).to(torch.float32)
            # batch_y = denormalize(batch_y, train_mean, train_std).to(torch.float32)
            loss = nn.MSELoss()(outputs, batch_y[:,-args.pred_len:,:])
            # 反向传播和优化
            loss.backward()  # 计算梯度（反向传播）
            optimizer.step()  # 更新参数

    # 对比方法测试
    contrast_model.eval()  # 设置为评估模式
    all_true = np.array([])
    cycle = np.array([])
    all_mean = np.array([])
    all_std = np.array([])
    for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in tqdm(enumerate(contrast_test_dataloader)):
        batch_y = batch_y[:,-args.pred_len:,:]
        batch_y_mark = batch_y_mark[:,-args.pred_len:]
        predictions = torch.stack([
            (contrast_model(batch_x, batch_y))
            for _ in range(10)])
        # 计算均值和标准差
        mean_prediction = predictions.mean(dim=0)
        std_prediction = predictions.std(dim=0)
        # outputs = denormalize(outputs, test_mean, test_std).to(torch.float32)
        # batch_y = denormalize(batch_y, test_mean, test_std).to(torch.float32)
        if all_mean.shape[0] == 0:
            all_true = batch_y.detach().cpu().numpy()
            cycle = batch_y_mark.detach().cpu().numpy()
            all_mean = mean_prediction.detach().cpu().numpy()
            all_std = std_prediction.detach().cpu().numpy()
        else:
            all_true = np.concatenate((all_true, batch_y.detach().cpu().numpy()), axis=0)
            cycle = np.concatenate((cycle, batch_y_mark.detach().cpu().numpy()), axis=0)
            all_mean = np.concatenate((all_mean, mean_prediction.detach().cpu().numpy()), axis=0)
            all_std = np.concatenate((all_std, std_prediction.detach().cpu().numpy()), axis=0)
    # 绘图
    all_true = all_true.reshape(-1, all_true.shape[-1])
    all_mean = all_mean.reshape(-1, all_mean.shape[-1])
    all_std = all_std.reshape(-1, all_std.shape[-1])
    cycle = cycle.reshape(-1)
    lower_bound = all_mean - 2.576 * all_std
    upper_bound = all_mean + 2.576 * all_std
    plt.figure(figsize=(10, 6))
    plt.plot(cycle, all_true, label="ture", color="red")  #
    plt.plot(cycle, all_mean, label="prediction", color="blue")  #
    plt.fill_between(cycle, lower_bound.flatten(), upper_bound.flatten(), color="blue",
                     alpha=0.5, label="prediction 99% Confidence Interval")  # 置信区间

    plt.title("Prediction and true", fontsize=18)
    plt.xlabel("cycle", fontsize=16)
    plt.ylabel("Capacity", fontsize=16)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig('results/NASA/precent_10_trainset_contrast/'+model_name+'_prediction_' + battery_name + '.png')
    np.savetxt('results/NASA/precent_10_trainset_contrast/'+model_name+'_prediction_' + battery_name + '.csv', np.column_stack((
        cycle, all_mean, all_true)), delimiter=',', header='index,prediction,true', comments='')
    print("MAE:",np.mean(np.abs(all_true - all_mean)))
    print("RMSE",np.sqrt(np.mean((all_true - all_mean) ** 2)))

    # 退出
    exit(0)
    # model = MAML(model, args)
    # # 加载数据
    # all_test_data = data_provider_KAN(args, flag='all')
    #
    # device = "cuda:0"
    # device1 = "cuda:1"
    # model = model.to(torch.bfloat16).to(device)
    # # 打印模型的所有层名字和参数
    # for name, param in model.state_dict().items():
    #     print(f"Layer: {name}, Parameters: {param.size()}")
    # exit(0)
    '''
    

    from models.KAN import *
    from torch.utils.data import DataLoader, TensorDataset


    def standardize(data, mean=None, std=None):
        if mean is None or std is None:
            mean = data.mean(dim=0, keepdim=True)
            std = data.std(dim=0, keepdim=True)
        return (data - mean) / (std + 1e-8), mean, std


    def denormalize(normalized_data, mean, std):
        return normalized_data * std + mean


    # 离线模型训练过程
    # def train(model, dataloader, optimizer, criterion, device, epochs=100):
    #     model.train()
    #     for kan_epoch in tqdm(range(epochs), desc="Training Progress"):
    #         for batch_data, batch_labels in dataloader:  # 遍历每个批次
    #             optimizer.zero_grad()
    #
    #             # 将数据移到适当的设备（GPU 或 CPU）
    #             batch_data, batch_labels = batch_data.to(device), batch_labels.to(device)
    #
    #             # 前向传播
    #             outputs = model(batch_data)
    #             loss = criterion(outputs, batch_labels, model)
    #
    #             # 反向传播和优化
    #             loss.backward()
    #             optimizer.step()
    #
    #         if (kan_epoch + 1) % 10 == 0:
    #             print(f"Epoch [{kan_epoch + 1}/{kan_epoch}], Loss: {loss.item():.4f}")
    #
    #
    # # 创建模型
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # model = KANNetwork().to(device)
    #
    # # 损失函数和优化器
    # # criterion = nn.MSELoss()
    # optimizer = optim.Adam(model.parameters(), lr=0.001)
    #
    # # 训练数据集
    # train_set_data = ['CS2_35', 'CS2_36', 'CS2_37']
    # test_set_data = 'CS2_38'
    # for train_set in train_set_data:
    #     # 加载数据
    #     data_set_kan = data_provider_KAN(args, train_name=train_set, test_name=test_set_data, flag='before')
    #     # 归一化数据
    #     train_data, mean1, std1 = standardize(data_set_kan['train_input'])
    #     print(train_set, ' mean:', mean1)
    #     print(train_set, ' std:', std1)
    #     test_data, _, _ = standardize(data_set_kan['test_input'], mean1, std1)
    #     # train_labels, mean, std = standardize(data_set_kan['train_label'])
    #     # test_labels, _, _ = standardize(data_set_kan['test_label'])
    #     train_labels = data_set_kan['train_label']
    #     test_labels = data_set_kan['test_label']
    #
    #     train_data, train_labels = train_data.to(device).to(torch.float32), train_labels.to(device).to(torch.float32)
    #     test_data, test_labels = test_data.to(device).to(torch.float32), test_labels.to(device).to(torch.float32)
    #
    #     # 创建训练数据集并设置 shuffle=True 进行数据打乱
    #     train_dataset = TensorDataset(train_data, train_labels)
    #     train_dataloader = DataLoader(train_dataset, batch_size=24, shuffle=True)
    #
    #     # 训练模型
    #     train(model, train_dataloader, optimizer, loss_with_l1, device, epochs=100)
    #
    #     # 在测试集上评估
    #     model.eval()
    #     with torch.no_grad():
    #         normalized_test_output = model(test_data).cpu()
    #         predicted_test_output = normalized_test_output
    #         # predicted_test_output = denormalize(normalized_test_output, mean.cpu(), std.cpu()).numpy()
    #         # true_test_values = denormalize(test_labels.cpu(), mean.cpu(), std.cpu()).numpy()
    #
    #     # 计算 RMSE
    #     rmse = np.sqrt(mean_squared_error(test_labels.cpu(), predicted_test_output))
    #     print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
    # # 保存整个模型
    # torch.save(model, 'checkpoints/NASA-before-kan-CS35-37.pth')
    # # 使用np.savetxt保存为CSV文件
    # np.savetxt('results/NASA/KAN/before-kan-CS35-37.csv', np.column_stack((predicted_test_output, test_labels.cpu())),
    #            delimiter=',', header='Predicted, True', comments='')
    # exit(0)

    time_now = time.time()

    train_steps = len(train_loader)
    # train_steps = len(only_test_loader)
    early_stopping = EarlyStopping(patience=args.patience)

    trained_parameters = []
    for p in model.parameters():
        if p.requires_grad is True:
            trained_parameters.append(p)
            p.data = p.data.contiguous()

    model_optim = optim.Adam(trained_parameters, lr=args.learning_rate)

    if args.lradj == 'COS':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(model_optim, T_max=20, eta_min=1e-8)
    else:
        scheduler = lr_scheduler.OneCycleLR(optimizer=model_optim,
                                            steps_per_epoch=train_steps,
                                            pct_start=args.pct_start,
                                            epochs=args.train_epochs,
                                            max_lr=args.learning_rate)
    '''
    # 检查早停检查点是否存在
    start_epoch = 0
    checkpoint_path = path + '/checkpoint.pth'
    if os.path.isfile(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=lambda storage, loc: storage)
        model.load_state_dict(checkpoint['model_state_dict'])
        scheduler.load_state_dict(checkpoint['lr_scheduler_state_dict'])
        start_epoch = checkpoint['epoch']
    else:
        print("No checkpoint found, starting training from scratch.")
    '''

    criterion = nn.MSELoss()
    mae_metric = nn.L1Loss()

    #
    # train_loader, vali_loader, test_loader, model, model_optim, scheduler = accelerator.prepare(
    #     train_loader, vali_loader, test_loader, model, model_optim, scheduler)
    # only_test_loader, model, model_optim, scheduler = accelerator.prepare(
    #     only_test_loader, model, model_optim, scheduler)

    parameters = filter(lambda p: p.requires_grad, model.parameters())

    # Initialize DeepSpeed to use the following features
    # 1) Distributed model.
    # 2) Distributed data loader.
    # 3) DeepSpeed optimizer.
    battery_name = 'CS2_36'
    model_path = 'checkpoints/improve_KAN_experiment/CACLE-improve_KAN-LLAMA-mul-feature-epoch4-batch4-' + battery_name + '.pth'
    start_epoch = 0

    # if args.is_training:
    model_engine, optimizer, deepspeed_train_loader, _ = deepspeed.initialize(args=args, model=model,
                                                                              model_parameters=parameters,
                                                                              training_data=train_data)
    deepspeed_test_loader = test_loader

    if args.use_amp:
        scaler = torch.cuda.amp.GradScaler()

    # if os.path.exists(model_path):
    #     start_epoch, _ = model_engine.load_checkpoint(model_path, tag=None)
    # print("start_epoch:",start_epoch)
    # torch.backends.cudnn.enabled = False

    # 开始训练
    if args.is_training:
        all_loss = np.array([])
        rul_handler = RulHandler()
        # battery_index = train_data.battery_index
        # logger.info("battery_index:{}".format(battery_index))
        # threshold = 0.5
        # model_engine = model
        # deepspeed_train_loader = train_loader

        # 解决LSTM中出现的CUDNN_STATUS_NOT_SUPPORTED问题
        # torch.backends.cudnn.enabled = False

        for epoch in range(start_epoch + 1, args.train_epochs):
            iter_count = 0
            train_loss = []
            '''多GPU变量'''
            epoch_output_0 = np.array([])
            epoch_output_1 = np.array([])
            epoch_y_0 = np.array([])
            epoch_y_1 = np.array([])
            indexes_0 = np.array([])
            indexes_1 = np.array([])
            '''单GPU变量'''
            prediction = np.array([])
            true = np.array([])

            # model.train()
            epoch_time = time.time()
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in tqdm(enumerate(deepspeed_train_loader)):
                iter_count += 1
                batch_x = batch_x.float().to(model_engine.device)
                batch_y = batch_y.float().to(model_engine.device)
                batch_x_mark = batch_x_mark.float().to(model_engine.device)
                batch_y_mark = batch_y_mark.float().to(model_engine.device)
                # decoder input
                dec_inp = torch.zeros([batch_y.shape[0], args.pred_len, batch_y.shape[-1]]).float().to(
                    model_engine.device)
                # dec_inp = torch.cat([batch_y[:, :15, :], dec_inp], dim=1).float().to(model_engine.device)
                dec_inp = torch.cat([batch_y[:, :args.label_len, :], dec_inp], dim=1).float().to(model_engine.device)

                
                outputs = model_engine(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                # outputs = model_engine(batch_x.to(model_engine.device))

                loss = criterion(outputs, batch_y[:, -args.pred_len:, :].to(model_engine.device))
                # loss = 0.3*criterion(outputs[:, -args.pred_len:, 0], batch_y[:, -args.pred_len:, 0])+0.3*criterion(outputs[:, -args.pred_len:, 1], batch_y[:, -args.pred_len:, 1])+0.4*criterion(outputs[:, -args.pred_len:, 2], batch_y[:, -args.pred_len:, 2])
                train_loss.append(loss.item())

                if (i + 1) % 2 == 0:
                    print(
                        "\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((args.train_epochs - epoch) * train_steps - i)
                    epoch_left_time = speed * (train_steps - i)
                    print(
                        '\tspeed: {:.4f}s/iter; left time: {:.4f}s; current epoch left time: {:.4f}s'.format(speed,
                                                                                                             left_time,
                                                                                                             epoch_left_time))
                    iter_count = 0
                    time_now = time.time()

                if args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    model_engine.backward(loss)
                    model_engine.step()

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))

            train_loss = np.average(train_loss)
            # if (epoch >10) and (epoch % 10 == 9) and ((train_loss - last_loss) < 1e-7):
            #     break
            # if epoch % 10 == 0:
            #     last_loss = train_loss
            all_loss = np.append(all_loss, train_loss)

            if args.lradj != 'TST':
                if args.lradj == 'COS':
                    scheduler.step()
                    accelerator.print("lr = {:.10f}".format(model_optim.param_groups[0]['lr']))
                else:
                    if epoch == 0:
                        args.learning_rate = model_optim.param_groups[0]['lr']
                        print("lr = {:.10f}".format(model_optim.param_groups[0]['lr']))
                    # adjust_learning_rate(None, model_optim, scheduler, epoch + 1, args, printout=True)

            else:
                print('Updating learning rate to {}'.format(scheduler.get_last_lr()[0]))
        with open('all_loss.csv', 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(all_loss)
        # torch.save(model.state_dict(), model_path)
        model_engine.save_checkpoint(model_path)

    # 开始测试
    # else:

    # 多特征预测加载整个模型
    # KAN_before_model = torch.load('checkpoints/NASA-before-kan-CS35-37.pth')
    KAN_before_model = torch.load('checkpoints/LLM-before.pth')
    KAN_after_model = torch.load('checkpoints/NASA-after-kan-CS35-37.pth')
    # 加上改进型的KAN
    # KAN_after_model = torch.load('checkpoints/improve-kan.pth')
    KAN_before_model.eval()  # 设置为评估模式
    KAN_after_model.eval()  # 设置为评估模式
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 加载数据
    all_test_data = data_provider_KAN(args, test_name=battery_name, flag='all')

    # 归一化数据
    # _, mean, std = standardize(all_test_data['test_input'].reshape(-1, 4))
    if battery_name == 'CS2_35':
        mean = torch.tensor([[3.9756, 0.0135, 3.6134, 0.0465]],
                            dtype=torch.float64)
        std = torch.tensor([[0.0253, 0.0021, 0.0434, 0.0043]],
                           dtype=torch.float64)
        after_kan_input_mean = torch.tensor([[3.9756, 0.0135, 3.6134, 0.0465, 3.3028, 0.6769, 2.7953]],
                                            dtype=torch.float64)
        after_kan_input_std = torch.tensor([[0.0253, 0.0021, 0.0434, 0.0043, 0.8291, 0.0979, 0.5372]],
                                           dtype=torch.float64)
        after_kan_mean = torch.tensor([[0.9181]], dtype=torch.float64)
        after_kan_std = torch.tensor([[0.1283]], dtype=torch.float64)
    elif battery_name == 'CS2_36':
        mean = torch.tensor([[3.9702, 0.0141, 3.6236, 0.0471]],
                            dtype=torch.float64)
        std = torch.tensor([[0.0226, 0.0023, 0.0362, 0.0044]],
                           dtype=torch.float64)
        after_kan_input_mean = torch.tensor([[3.9702, 0.0141, 3.6236, 0.0471, 3.4694, 0.6840, 2.8499]],
                                            dtype=torch.float64)
        after_kan_input_std = torch.tensor([[0.0226, 0.0023, 0.0362, 0.0044, 0.8769, 0.0909, 0.5167]],
                                           dtype=torch.float64)
        after_kan_mean = torch.tensor([[0.9364]], dtype=torch.float64)
        after_kan_std = torch.tensor([[0.1279]], dtype=torch.float64)
    elif battery_name == 'CS2_37':
        mean = torch.tensor([[3.9757, 0.0134, 3.6153, 0.0472]],
                            dtype=torch.float64)
        std = torch.tensor([[0.0244, 0.0020, 0.0409, 0.0047]],
                           dtype=torch.float64)
        after_kan_input_mean = torch.tensor([[3.9757, 0.0134, 3.6153, 0.0472, 3.2780, 0.6659, 2.7272]],
                                            dtype=torch.float64)
        after_kan_input_std = torch.tensor([[0.0244, 0.0020, 0.0409, 0.0047, 0.8476, 0.0962, 0.5361]],
                                           dtype=torch.float64)
        after_kan_mean = torch.tensor([[0.9070]], dtype=torch.float64)
        after_kan_std = torch.tensor([[0.1293]], dtype=torch.float64)

    # 获取训练数据的均值和标准差
    _, train_mean, train_std = standardize(all_test_data['train_input'])
    test_data_standardize, _, _ = standardize(all_test_data['test_input'], train_mean, train_std)
    after_KAN_train_data = data_provider_KAN(args, train_name=battery_name, flag='after')
    _, after_KAN_mean, after_KAN_std = standardize(after_KAN_train_data['train_input'])
    # _, after_kan_input_mean, after_kan_input_std = standardize(torch.from_numpy(
    #     all_test_data['llm_predict'][:len(all_test_data['llm_predict'])]))
    # test_labels, _, _ = standardize(all_test_data['test_label'])

    before_kan_mean = torch.tensor([[3.3028, 0.6769, 2.7953]], dtype=torch.float64)
    before_kan_std = torch.tensor([[0.8291, 0.0979, 0.5372]], dtype=torch.float64)
    # after_kan_input_mean = torch.tensor([[3.9756, 0.0135, 3.6134, 0.0465, 3.3028, 0.6769, 2.7953]], dtype=torch.float64)
    # after_kan_input_std = torch.tensor([[0.0253, 0.0021, 0.0434, 0.0043, 0.8291, 0.0979, 0.5372]], dtype=torch.float64)
    after_kan_input_mean_test = torch.tensor([[3.9592, 0.0147, 3.641, 0.0440, 3.997, 0.744, 3.163]],
                                             dtype=torch.float64)
    after_kan_input_std_test = torch.tensor([[0.0000794, 0.00000133, 0.000202, 0.0000048, 0.12, 0.000494, 0.0428]],
                                            dtype=torch.float64)
    # 消融实验
    # after_kan_input_mean = torch.tensor([[3.9756, 0.0135, 3.6134, 0.0465]], dtype=torch.float64)
    # after_kan_input_std = torch.tensor([[0.0253, 0.0021, 0.0434, 0.0043]], dtype=torch.float64)

    after_kan_mean_test = torch.tensor([[0.8496]], dtype=torch.float64)
    after_kan_std_test = torch.tensor([[0.1052]], dtype=torch.float64)
    # CS2_35 mean:0.9181 std:0.1283
    # CS2_36 mean:0.9364 std:0.1279
    # CS2_37 mean:0.9070 std:0.1293

    test_data, test_labels = all_test_data['test_input'].to(torch.float32), all_test_data['test_label'].to(
        torch.float32)
    test_cycle_x, test_cycle_y = all_test_data['test_cycle_x'].to(torch.float32), all_test_data['test_cycle_y'].to(
        torch.float32)
    test_dataset = TensorDataset(test_data, test_data_standardize.to(torch.float32), test_labels, test_cycle_x,
                                 test_cycle_y)
    deepspeed_test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False)

    load_path, client_state = model_engine.load_checkpoint(model_path)
    logger.info("load model from {}".format(load_path))
    # model.load_state_dict(torch.load(model_path))
    # model.eval()
    # device="cpu"
    # model.to(device)
    all_predict = np.array([])
    all_true = np.array([])
    all_index = np.array([])
    all_mean = np.array([])
    all_std = np.array([])
    all_predict1 = np.array([])
    all_true1 = np.array([])
    all_fusion_features = np.array([])
    all_llm_predict = np.array([])
    all_llm_true = np.array([])
    all_batch_x = np.array([])
    '''多GPU变量'''
    epoch_output_0 = np.array([])
    epoch_output_1 = np.array([])
    epoch_y_0 = np.array([])
    epoch_y_1 = np.array([])
    indexes_0 = np.array([])
    indexes_1 = np.array([])
    # threshold = torch.tensor(test_data.__len__() * 0.5)
    # logger.info(f'Threshold is {threshold}')
    rul_handler = RulHandler()
    total_mse = 0
    total_mae = 0


    def all_model_forward():
        normalized_test_output = KAN_before_model(batch_x_standardize.float().to(model_engine.device)).cpu()
        # prediction_1 = denormalize(normalized_test_output, before_kan_mean, before_kan_std).numpy()
        fusion_features = np.concatenate((batch_x.cpu(), normalized_test_output), axis=2)
        # 消融实验
        # fusion_features = batch_x
        normalized_fusion_features, _, _ = standardize(fusion_features, after_KAN_mean.numpy(), after_KAN_std.numpy())
        normalized_fusion_features = torch.from_numpy(normalized_fusion_features).to(model_engine.device)
        future_fusion_features = model_engine(normalized_fusion_features, batch_x_mark, dec_inp, batch_y_mark, False)
        # future_fusion_features_standardize, _, _ = standardize(future_fusion_features.cpu(), after_kan_input_mean,
        #                                                        after_kan_input_std)
        prediction2 = KAN_after_model(future_fusion_features.float().to(model_engine.device)).cpu()
        # pre_capacity = denormalize(prediction2, after_kan_mean, after_kan_std)
        pre_capacity = prediction2
        return pre_capacity


    with torch.no_grad():
        # if torch.distributed.get_rank() == 0:
        logger.info(f"test dataset size is {test_data.__len__()}")
        for i, (batch_x, batch_x_standardize, batch_y, batch_x_mark, batch_y_mark) in tqdm(
                enumerate(deepspeed_test_loader)):
            batch_x = batch_x.float().to(model_engine.device)
            batch_x_standardize = batch_x_standardize.float().to(model_engine.device)
            batch_y = batch_y.float().to(model_engine.device)
            batch_x_mark = batch_x_mark.float().to(model_engine.device)
            batch_y_mark = batch_y_mark.float().to(model_engine.device)
            # index = index.float().to(device)

            # decoder input
            dec_inp = torch.zeros([batch_y.shape[0], args.pred_len, batch_y.shape[-1]]).float().to(model_engine.device)
            dec_inp = torch.cat([batch_y[:, :args.label_len, :], dec_inp], dim=1).float().to(model_engine.device)

            KAN_before_model = KAN_before_model.to(model_engine.device)
            KAN_after_model = KAN_after_model.to(model_engine.device)

            # encoder - decoder
            if args.use_amp:
                with torch.cuda.amp.autocast():
                    if args.output_attention:
                        outputs = model_engine(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                    else:
                        outputs = model_engine(batch_x, batch_x_mark, dec_inp, batch_y_mark)
            else:
                if args.output_attention:
                    outputs = model_engine(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                else:
                    pass
                    # outputs = model_engine(batch_x, batch_x_mark, dec_inp, batch_y_mark, False)

            # outputs, batch_y = accelerator.gather_for_metrics((outputs, batch_y))

            # 蒙特卡洛采样
            mc_samples = 10
            # weights = torch.tensor([0.3, 0.3, 0.4]).to(model_engine.device)
            predictions = torch.stack([
                (all_model_forward())
                for _ in range(mc_samples)])
            # 计算均值和标准差
            mean_prediction = predictions.mean(dim=0)
            std_prediction = predictions.std(dim=0)
            f_dim = -1 if args.features == 'MS' else 0
            # outputs = outputs[:, -args.pred_len:, f_dim:]
            # batch_y = batch_y[:, -args.pred_len:, f_dim:].to(accelerator.device)

            # pred = outputs.detach()
            pred = mean_prediction.detach()
            print("pred:", pred.shape)
            true = batch_y[:, -args.pred_len:, :].detach()
            print("ture:", true.shape)

            if all_predict.shape[0] == 0:
                all_predict = pred.cpu().numpy()
                all_true = true.cpu().numpy()
                all_mean = mean_prediction.detach().cpu().numpy()
                all_std = std_prediction.detach().cpu().numpy()

            else:
                all_predict = np.concatenate((all_predict, pred.cpu().numpy()), axis=0)
                all_true = np.concatenate((all_true, true.cpu().numpy()), axis=0)
                all_mean = np.concatenate((all_mean, mean_prediction.detach().cpu().numpy()), axis=0)
                all_std = np.concatenate((all_std, std_prediction.detach().cpu().numpy()), axis=0)


            npindex = batch_y_mark[:, 0].cpu().numpy()
            index_expend = np.arange(npindex[-1], npindex[-1] + len(npindex) * args.pred_len)
            all_index = np.append(all_index, index_expend)

            pred = pred.cpu()
            true = true.cpu()
            mse_loss = criterion(pred, true)
            mae_loss = mae_metric(pred, true)
            # 累加损失
            total_mse += mse_loss.item() * args.batch_size
            total_mae += mae_loss.item() * args.batch_size
    # 计算平均损失
    average_mse = total_mse / len(all_predict)
    average_mae = total_mae / len(all_predict)
    # 计算RMSE
    rmse = np.sqrt(average_mse)

    logger.info('mse:{}, mae:{}, rmse:{}'.format(average_mse, average_mae, rmse))
    # 计算 99% 置信区间
    # print(all_mean.shape)
    # lower_bound = all_mean - 2.576 * all_std
    # upper_bound = all_mean + 2.576 * all_std
    #
    # all_true = all_true.flatten()
    # all_mean = all_mean.flatten()
    # all_std = all_std.flatten()
    # all_predict = all_predict.flatten()
    # lower_bound = lower_bound.flatten()
    # upper_bound = upper_bound.flatten()
    # all_true = all_true.reshape(-1, all_true.shape[-1])
    # all_mean = all_mean.reshape(-1, all_mean.shape[-1])
    # lower_bound = lower_bound.reshape(-1, lower_bound.shape[-1])
    # upper_bound = upper_bound.reshape(-1, upper_bound.shape[-1])
    # all_predict1 = all_predict1.reshape(-1, all_predict1.shape[-1])
    # all_llm_predict = all_llm_predict.reshape(-1, all_llm_predict.shape[-1])
    # all_fusion_features = all_fusion_features.reshape(-1, all_fusion_features.shape[-1])
    # all_batch_x = all_batch_x.reshape(-1, all_batch_x.shape[-1])

    # 绘图
    print("all_true:", all_true.shape)
    print("all_predict", all_predict.shape)
    # plt.figure(figsize=(10, 6))
    # plt.plot(np.linspace(1, len(all_true) + 1, len(all_true)), all_true, label="ture", color="red")  #
    # plt.plot(np.linspace(1, len(all_mean) + 1, len(all_mean)), all_mean, label="prediction mean", color="blue")  #
    # plt.fill_between(np.linspace(1, len(all_mean) + 1, len(all_mean)), lower_bound, upper_bound, color="blue",
    #                  alpha=0.5, label="prediction 99% Confidence Interval")  # 置信区间

    # 图形细节
    # plt.title("Prediction with 99% Confidence Interval", fontsize=18)
    # plt.xlabel("cycle", fontsize=16)
    # plt.ylabel("Capacity", fontsize=16)
    # plt.legend()
    # plt.grid(alpha=0.3)
    # plt.savefig('results/CALCE/KAN-LLM/' + battery_name + 'prediction.png')
    # 保存为 CSV 文件并添加列标题(只有LLM时使用）
    # header = ("pred_indirect_peak_IC, pred_SoH, pred_capacity, true_indirect_peak_IC, true_SoH, true_capacity,"
    #           "pred_mean_indirect_peak_IC, pred_mean_SoH, pred_mean_capacity,"
    #           "pred_std_indirect_peak_IC, pred_std_SoH, pred_std_capacity")
    # # np.savetxt(battery_name+'-multi-feature-pred-true.csv', np.column_stack((all_predict, all_true, all_mean, all_std)), delimiter=',',header=header)
    # # 将二维数组从增加一列，新添加的列的值全部为0
    # column_index = np.array(train_data.pre_index)[:len(all_mean), np.newaxis]
    # np.savetxt('results/CALCE/KAN-LLM/' + battery_name + args.model + 'prediction-afterTest.csv', np.column_stack((
    #     column_index,all_mean,lower_bound, upper_bound)), delimiter=',', header='index,mean,lower_bound,upper_bound')
    # true_index = np.arange(len(train_data.origin_capacity))
    # np.savetxt('results/CALCE/KAN-LLM/' + battery_name + args.model + 'label-afterTest.csv', np.column_stack((true_index,
    #                                                                                                        train_data.origin_input)),
    #            delimiter=',')
    #保存为CSV文件并添加列标题(全模型验证时使用）
    # column_index = np.array(all_test_data['pre_index'])[:len(all_mean), np.newaxis]
    # np.savetxt('results/CALCE/KAN-LLM/' + battery_name + args.model + 'prediction-afterTest.csv', np.column_stack((
    #     column_index, all_mean, all_true, lower_bound, upper_bound)), delimiter=',',
    #            header='index,prediction,true,lower_bound,upper_bound')
    # true_index = np.arange(len(train_data.origin_capacity))
    # np.savetxt('results/CALCE/KAN-LLM/' + battery_name + args.model + 'label-afterTest.csv',
    #            np.column_stack((true_index, train_data.origin_input)), delimiter=',')

    # true_index = np.arange(len(train_data.origin_capacity))
    # np.savetxt('results/NASA/true.csv', np.column_stack((true_index[:train_data.__len__()+32],
    #                                                   train_data.origin_capacity[:train_data.__len__()+32])), delimiter=',')
    np.savetxt('results/CALCE/Ablation/Ablation_prediction_' + battery_name + '.csv',
               np.column_stack((all_index.reshape(-1), all_mean.reshape(-1), all_std.reshape(-1))), delimiter=',')
    np.savetxt('results/CALCE/Ablation/true_' + battery_name + '.csv', all_true.reshape(-1), delimiter=',')
    # plot_and_save(all_true, all_predict)
'''
            # 多GPU数据保存方法
            if torch.distributed.get_rank() == 0:
                epoch_output_0 = np.append(epoch_output_0, outputs[:, -1, 0].detach().cpu().numpy())
                epoch_y_0 = np.append(epoch_y_0, batch_y[:, -1, 0].detach().cpu().numpy())
                indexes_0 = np.append(indexes_0, index.cpu().numpy())
            if torch.distributed.get_rank() == 1:
                epoch_output_1 = np.append(epoch_output_1, outputs[:, -1, 0].detach().cpu().numpy())
                epoch_y_1 = np.append(epoch_y_1, batch_y[:, -1, 0].detach().cpu().numpy())
                indexes_1 = np.append(indexes_1, index.cpu().numpy())

            # indexes = np.append(indexes, batch_y_mark.cpu().numpy())
            # all_true = np.concatenate((all_true, true.reshape(-1).cpu()))
            # all_predict = np.concatenate((all_predict, pred.reshape(-1).cpu()))

        if len(epoch_output_0) > 0:
            # 将索引和数据合并到一个数组中，并按照索引排序
            combined_array = np.column_stack((indexes_0, epoch_output_0))
            sorted_array = combined_array[combined_array[:, 0].argsort()]
            # 将排序后的结果保存到 CSV 文件中
            np.savetxt('prediction-afterTest-GPU0.csv', sorted_array, delimiter=',',
                       fmt='%f', header='Index,Data',
                       comments='')
            combined_array_y = np.column_stack((indexes_0, epoch_y_0))
            sorted_array_y = combined_array_y[combined_array_y[:, 0].argsort()]
            # 将排序后的结果保存到 CSV 文件中
            np.savetxt('true-afterTest-GPU0.csv', sorted_array_y,
                       delimiter=',',
                       fmt='%f', header='Index,Data',
                       comments='')
        if len(epoch_output_1) > 0:
            # 将索引和数据合并到一个数组中，并按照索引排序
            combined_array = np.column_stack((indexes_1, epoch_output_1))
            sorted_array = combined_array[combined_array[:, 0].argsort()]
            # 将排序后的结果保存到 CSV 文件中
            np.savetxt('prediction-afterTest-GPU1.csv', sorted_array, delimiter=',',
                       fmt='%f', header='Index,Data',
                       comments='')
            combined_array_y = np.column_stack((indexes_1, epoch_y_1))
            sorted_array_y = combined_array_y[combined_array_y[:, 0].argsort()]
            # 将排序后的结果保存到 CSV 文件中
            np.savetxt('true-afterTest-GPU1.csv', sorted_array_y,
                       delimiter=',',
                       fmt='%f', header='Index,Data',
                       comments='')
'''

# accelerator.wait_for_everyone()
# if accelerator.is_local_main_process:
#     path = './checkpoints'  # unique checkpoint saving path
#     del_files(path)  # delete checkpoint files
#     accelerator.print('success delete checkpoints')
