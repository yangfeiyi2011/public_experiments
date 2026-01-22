from math import sqrt

import torch
import torch.nn as nn

from transformers import LlamaConfig, LlamaModel, LlamaTokenizer, GPT2Config, GPT2Model, GPT2Tokenizer, BertConfig, \
    BertModel, BertTokenizer, PreTrainedTokenizerFast, LlamaForCausalLM
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from layers.Embed import PatchEmbedding
import transformers
from layers.StandardNorm import Normalize

import json
import os
import sys
import time
from pathlib import Path
from fairscale.nn.model_parallel.initialize import (
    get_model_parallel_rank,
    initialize_model_parallel,
    model_parallel_is_initialized,
)

from models.GNN import GNNFusionModel

transformers.logging.set_verbosity_error()


class FlattenHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        return x


class Model(nn.Module):

    def __init__(self, configs, patch_len=16, stride=8):
        super(Model, self).__init__()
        self.task_name = configs.task_name
        self.pred_len = configs.pred_len
        self.seq_len = configs.seq_len
        self.d_ff = configs.d_ff
        self.top_k = 5
        self.d_llm = configs.llm_dim
        self.patch_len = configs.patch_len
        self.stride = configs.stride
        # configs.llm_model = 'BERT'
        configs.llm_model = 'LLAMA3'

        if configs.llm_model == 'LLAMA':
            # self.llama_config = LlamaConfig.from_pretrained('/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/')
            # self.llama_config = LlamaConfig.from_pretrained('huggyllama/llama-7b')
            # self.llama_config = LlamaConfig.from_pretrained('/data/code/llama3/Meta-Llama-3-8B')

            # 读取params.json文件
            with open('/data/code/llama3/Meta-Llama-3-8B/configs.json', 'r') as f:
                params = json.loads(f.read())
            model_args: ModelArgs = ModelArgs(
                max_seq_len=512,
                max_batch_size=24,
                **params,
            )

            # 创建LlamaConfig对象
            self.llama_config = LlamaConfig(**params)
            self.llama_config.num_hidden_layers = configs.llm_layers
            self.llama_config.output_attentions = True
            self.llama_config.output_hidden_states = True
            try:
                # 加载模型权重
                model_path = '/data/code/llama3/Meta-Llama-3-8B/consolidated.00.pth'
                state_dict = torch.load(model_path, map_location='cuda')
                # 创建模型对象
                self.llm_model = Transformer(model_args)
                self.llm_model.load_state_dict(state_dict, strict=False)
                # self.llm_model = LlamaModel.from_pretrained(
                #     # "/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/",
                #     '/data/code/llama3/Meta-Llama-3-8B',
                #     trust_remote_code=True,
                #     local_files_only=True,
                #     config=self.llama_config,
                # load_in_4bit=True
                # )
            except EnvironmentError:  # downloads model from HF is not already done
                print("Local model files not found. Attempting to download...")
                self.llm_model = LlamaModel.from_pretrained(
                    # "/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/",
                    'huggyllama/llama-7b',
                    trust_remote_code=True,
                    local_files_only=False,
                    config=self.llama_config,
                    # load_in_4bit=True
                )
            try:
                # 加载tokenizer.model
                self.tokenizer = Tokenizer(model_path='/data/code/llama3/Meta-Llama-3-8B/tokenizer.model')
                # self.tokenizer = LlamaTokenizer.from_pretrained(
                #     # "/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/tokenizer.model",
                #     '/data/code/llama3/Meta-Llama-3-8B',
                #     trust_remote_code=True,
                #     local_files_only=True
                # )
            except EnvironmentError:  # downloads the tokenizer from HF if not already done
                print("Local tokenizer files not found. Atempting to download them..")
                self.tokenizer = LlamaTokenizer.from_pretrained(
                    # "/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/tokenizer.model",
                    'huggyllama/llama-7b',
                    trust_remote_code=True,
                    local_files_only=False
                )
        elif configs.llm_model == 'GPT2':
            self.gpt2_config = GPT2Config.from_pretrained('openai-community/gpt2')

            self.gpt2_config.num_hidden_layers = configs.llm_layers
            self.gpt2_config.output_attentions = True
            self.gpt2_config.output_hidden_states = True
            try:
                self.llm_model = GPT2Model.from_pretrained(
                    'openai-community/gpt2',
                    trust_remote_code=True,
                    local_files_only=True,
                    config=self.gpt2_config,
                )
            except EnvironmentError:  # downloads model from HF is not already done
                print("Local model files not found. Attempting to download...")
                self.llm_model = GPT2Model.from_pretrained(
                    'openai-community/gpt2',
                    trust_remote_code=True,
                    local_files_only=False,
                    config=self.gpt2_config,
                )

            try:
                self.tokenizer = GPT2Tokenizer.from_pretrained(
                    'openai-community/gpt2',
                    trust_remote_code=True,
                    local_files_only=True
                )
            except EnvironmentError:  # downloads the tokenizer from HF if not already done
                print("Local tokenizer files not found. Atempting to download them..")
                self.tokenizer = GPT2Tokenizer.from_pretrained(
                    'openai-community/gpt2',
                    trust_remote_code=True,
                    local_files_only=False
                )
        elif configs.llm_model == 'BERT':
            # self.bert_config = BertConfig.from_pretrained('google-bert/bert-base-uncased')
            self.bert_config = BertConfig.from_pretrained('/home/wzjing/code/Time-LLM/Bert')
            self.bert_config.num_hidden_layers = configs.llm_layers
            self.bert_config.output_attentions = True
            self.bert_config.output_hidden_states = True
            try:
                self.llm_model = BertModel.from_pretrained(
                    # 'google-bert/bert-base-uncased',
                    '/home/wzjing/code/Time-LLM/Bert',
                    trust_remote_code=True,
                    local_files_only=True,
                    config=self.bert_config,
                )
            except EnvironmentError:  # downloads model from HF is not already done
                print("Local model files not found. Attempting to download...")
                self.llm_model = BertModel.from_pretrained(
                    'google-bert/bert-base-uncased',
                    trust_remote_code=True,
                    local_files_only=False,
                    config=self.bert_config,
                )

            try:
                self.tokenizer = BertTokenizer.from_pretrained(
                    # 'google-bert/bert-base-uncased',
                    '/home/wzjing/code/Time-LLM/Bert',
                    trust_remote_code=True,
                    local_files_only=True
                )
            except EnvironmentError:  # downloads the tokenizer from HF if not already done
                print("Local tokenizer files not found. Atempting to download them..")
                self.tokenizer = BertTokenizer.from_pretrained(
                    'google-bert/bert-base-uncased',
                    trust_remote_code=True,
                    local_files_only=False
                )
        elif configs.llm_model == 'LLAMA3':
            # model_dir = '/home/wzjing/.cache/huggingface/hub/models--meta-llama--Llama-3.2-1B/snapshots/4e20de362430cd3b72f300e6b0f18e50e7166e08/'
            model_dir = '/home/wzjing/code/Time-LLM/meta3.2-3B'

            try:
                self.llm_model = AutoModelForCausalLM.from_pretrained(model_dir)
            except EnvironmentError:  # downloads model from HF is not already done
                print("Local model files not found. Attempting to download...")
                pipe = pipeline("text-generation", model="meta-llama/Llama-3.2-1B")
                self.llm_model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-1B")

            try:
                self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
            except EnvironmentError:  # downloads the tokenizer from HF if not already done
                print("Local tokenizer files not found. Atempting to download them..")
        else:
            raise Exception('LLM model is not defined')

        if self.tokenizer.eos_token:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        else:
            pad_token = '[PAD]'
            self.tokenizer.add_special_tokens({'pad_token': pad_token})
            self.tokenizer.pad_token = pad_token

        # 遍历模型中的参数
        for param in self.llm_model.parameters():
            # 禁止梯度更新
            param.requires_grad = False

        if configs.prompt_domain:
            self.description = configs.content
        else:
            self.description = 'The Electricity Transformer Temperature (ETT) is a crucial indicator in the electric power long-term deployment.'

        self.dropout = nn.Dropout(configs.dropout)

        # 定义PatchEmbedding层，将序列数据转换成固定大小的特征图
        self.patch_embedding = PatchEmbedding(
            configs.d_model, self.patch_len, self.stride, configs.dropout)

        # 获取语言模型模型的输入嵌入层权重
        self.word_embeddings = self.llm_model.get_input_embeddings().weight
        # self.word_embeddings = self.llm_model.tok_embeddings.weight
        # 获取词汇表大小
        self.vocab_size = self.word_embeddings.shape[0]
        # 设置词汇表大小
        self.num_tokens = 1000
        # 设置映射层，将词汇表大小映射到num_tokens大小
        self.mapping_layer = nn.Linear(self.vocab_size, self.num_tokens)

        # 定义ReprogrammingLayer层，用于修改模型参数
        self.reprogramming_layer = ReprogrammingLayer(configs.d_model, configs.n_heads, self.d_ff, self.d_llm)

        # 计算patch的数量
        self.patch_nums = int((configs.seq_len - self.patch_len) / self.stride + 2)
        # 计算head_nf
        self.head_nf = self.d_ff * self.patch_nums

        # 如果task_name等于'long_term_forecast'或者'short_term_forecast'
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            '''
            用于将编码器（encoder）的输出投影到预测长度（`self.pred_len`）的FlattenHead对象。
            '''
            self.output_projection = FlattenHead(configs.enc_in, self.head_nf, self.pred_len,
                                                 head_dropout=configs.dropout)
        # 否则抛出未实现的异常
        else:
            raise NotImplementedError

        # GNN 融合
        # self.gnn = GNNFusionModel(1, 512, 1)

        self.normalize_layers = Normalize(configs.enc_in, affine=False)
        self.normalize_layers_out = Normalize(configs.c_out, affine=True)

        self.linear_layer = nn.Linear(3, 1)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            # return dec_out[:, -self.pred_len:]
            return dec_out
        return None

    def forecast(self, origin, x_mark_enc, x_dec, x_mark_dec):
        # 对输入进行归一化处理
        x_enc = self.normalize_layers(origin, 'norm')
        # output = self.normalize_layers_out(origin[:,:,-1:], 'norm')
        # 使用时序数列来预测，输入为一个Windows的capacity，输出为下一个步Windows的capacity
        # 获取输入的形状信息，B: batch size, T: 时间步长, N: 特征数
        B, T, N = x_enc.size()
        x_enc = x_enc.permute(0, 2, 1).contiguous().reshape(B * N, T, 1)

        # 计算输入的最小值、最大值、中位数、滞后项和趋势
        min_values = torch.min(x_enc, dim=1)[0]
        max_values = torch.max(x_enc, dim=1)[0]
        medians = torch.median(x_enc, dim=1).values
        lags = self.calcute_lags(x_enc)
        trends = x_enc.diff(dim=1).sum(dim=1)

        prompt = []
        for b in range(x_enc.shape[0]):
            min_values_str = str(min_values[b].tolist()[0])
            max_values_str = str(max_values[b].tolist()[0])
            median_values_str = str(medians[b].tolist()[0])
            lags_values_str = str(lags[b].tolist())

            # 构建一个prompt，包括数据集描述、任务描述和输入统计信息
            prompt_ = (
                f"Dataset description: {self.description}"
                f"Task description: forecast the Capacity of the {str(b+1)} step to the {str(b+1+T)} step given the previous {str(b)} step to the {str(b+T)} step information; "
                "Input statistics: "
                f"min value {min_values_str}, "
                f"max value {max_values_str}, "
                f"median value {median_values_str}, "
                f"the trend of input is {'upward' if trends[b] > 0 else 'downward'}, "
                f"top 5 lags are : {lags_values_str}<|<end_prompt>|>"
            )

            prompt.append(prompt_)
        # 将x_enc重新调整为原始形状
        x_enc = x_enc.reshape(B, N, T).permute(0, 2, 1).contiguous()

        # 使用tokenizer将prompt转换为张量形式，进行填充和截断操作
        prompt = self.tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, max_length=2048).input_ids

        # 获取prompt的词嵌入
        prompt_embeddings = self.llm_model.get_input_embeddings()(prompt.to(x_enc.device))  # (batch, prompt_token, dim)
        # 获取源嵌入并通过映射层调整
        source_embeddings = self.mapping_layer(self.word_embeddings.permute(1, 0)).permute(1, 0)

        # 再次调整x_enc的维度顺序
        x_enc = x_enc.permute(0, 2, 1).contiguous()
        # 通过patch embedding层进行处理，并得到编码输出和变量数目
        enc_out, n_vars = self.patch_embedding(x_enc.to(torch.bfloat16))
        # 通过重新编程层结合源嵌入对编码输出进行处理
        enc_out = self.reprogramming_layer(enc_out, source_embeddings, source_embeddings)
        # enc_out = enc_out.reshape(B, -1, enc_out.shape[-1])
        # 将prompt嵌入与编码输出拼接
        llama_enc_out = torch.cat([prompt_embeddings, enc_out], dim=1)
        # print(prompt_embeddings.shape)
        # print(llama_enc_out.shape)
        # exit(0)
        # 通过LLM模型的Decoder生成输出
        # dec_out = self.llm_model(inputs_embeds=llama_enc_out).last_hidden_state
        # dec_out = dec_out[:, :, :self.d_ff]
        # LLAMA3的输出是hidden_states
        dec_out = self.llm_model(inputs_embeds=llama_enc_out,output_hidden_states=True).hidden_states
        # 截取生成输出的前d_ff维度
        dec_out = dec_out[-1][:, :, :self.d_ff]

        # 调整Decoder输出的形状
        dec_out = torch.reshape(dec_out, (-1, n_vars, dec_out.shape[-2], dec_out.shape[-1]))
        dec_out = dec_out.permute(0, 1, 3, 2).contiguous()

        # 通过输出投影层将Decoder输出投影到预测维度
        dec_out = self.output_projection(dec_out[:, :, :, -self.patch_nums:])
        # 调整输出维度顺序
        dec_out = dec_out.permute(0, 2, 1).contiguous()
        # 边的定义（完全图）
        edge_index = torch.tensor([[0, 0, 1, 1, 2, 2],  # 从节点
                                   [1, 2, 0, 2, 0, 1]], dtype=torch.long)  # 到节点
        # edge_index 表示节点间的连接关系
        # batch, consequence, nodes = dec_out.shape
        # dec_out = dec_out.view(batch*consequence, nodes, 1)
        # dec_out = self.gnn(dec_out, edge_index.to(enc_out.device))
        # dec_out = dec_out.view(batch, consequence, nodes)

        # dec_out = self.linear_layer(dec_out)

        # 对输出进行反归一化处理
        dec_out = self.normalize_layers(dec_out, 'denorm')

        # dec_out_flat = dec_out.view(B, -1)
        # dec_out_flat = dec_out_flat.to(torch.bfloat16)
        # dec_out = self.linear_layer(dec_out_flat)
        # dec_out = dec_out[:, 0]
        # dec_out = dec_out.to(torch.float)
        # print(dec_out_flat.shape)

        # 返回最终的预测输出
        return dec_out.to(torch.float)

        '''
        使用电压电流温度作为输入，容量作为输出
        
        # 获取输入的形状信息，B: batch size, T: 时间步长, N: 特征数
        B, T, N = x_enc.size()
        # x_enc = x_enc.permute(0, 2, 1).contiguous().reshape(B * N, T, 1)

        # 计算输入的最小值、最大值、中位数、滞后项和趋势
        min_values = torch.min(x_enc, dim=1)[0]
        max_values = torch.max(x_enc, dim=1)[0]
        medians = torch.median(x_enc, dim=1).values
        lags = self.calcute_lags(x_enc)
        trends = x_enc.diff(dim=1).sum(dim=1)

        prompt = []
        for b in range(x_enc.shape[0]):
            lags_values_str = str(lags[b].tolist())

            prompt_ = (
                f"Dataset description: {self.description}"
                f"Task description: forecast the capacity of the battery given the voltage, current and temperature information in one cycle that includes a charging and a discharging cycle; "
                "Input statistics: "
                f"voltage min value {str(min_values[b].tolist()[0])}, "
                f"voltage max value {str(max_values[b].tolist()[0])}, "
                f"voltage median value {str(medians[b].tolist()[0])}, "
                f"the trend of the voltage is {'upward' if trends[b][0] > 0 else 'downward'}, "
                f"current min value {str(min_values[b].tolist()[1])}, "
                f"current max value {str(max_values[b].tolist()[1])}, "
                f"current median value {str(medians[b].tolist()[1])}, "
                f"the trend of the current is {'upward' if trends[b][1] > 0 else 'downward'}, "
                f"temperature min value {str(min_values[b].tolist()[2])}, "
                f"temperature max value {str(max_values[b].tolist()[2])}, "
                f"temperature median value {str(medians[b].tolist()[2])}, "
                f"the trend of the temperature is {'upward' if trends[b][2] > 0 else 'downward'}, "
                f"top 5 lags are : {lags_values_str}<|<end_prompt>|>"
            )

            prompt.append(prompt_)

        # 将x_enc重新调整为原始形状
        # x_enc = x_enc.reshape(B, N, T).permute(0, 2, 1).contiguous()

        # 使用tokenizer将prompt转换为张量形式，进行填充和截断操作
        prompt = self.tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, max_length=2048).input_ids

        # 获取prompt的词嵌入
        prompt_embeddings = self.llm_model.get_input_embeddings()(prompt.to(x_enc.device))  # (batch, prompt_token, dim)
        # 获取源嵌入并通过映射层调整
        source_embeddings = self.mapping_layer(self.word_embeddings.permute(1, 0)).permute(1, 0)

        # 再次调整x_enc的维度顺序
        x_enc = x_enc.permute(0, 2, 1).contiguous()
        # 通过patch embedding层进行处理，并得到编码输出和变量数目
        enc_out, n_vars = self.patch_embedding(x_enc.to(torch.bfloat16))
        # 通过重新编程层结合源嵌入对编码输出进行处理
        enc_out = self.reprogramming_layer(enc_out, source_embeddings, source_embeddings)
        enc_out = enc_out.reshape(B, -1, enc_out.shape[-1])
        # 将prompt嵌入与编码输出拼接
        llama_enc_out = torch.cat([prompt_embeddings, enc_out], dim=1)
        # 通过LLM模型的Decoder生成输出
        dec_out = self.llm_model(inputs_embeds=llama_enc_out).last_hidden_state
        # 截取生成输出的前d_ff维度
        dec_out = dec_out[:, :, :self.d_ff]
        print(dec_out.shape)

        # 调整Decoder输出的形状
        dec_out = torch.reshape(dec_out, (-1, n_vars, dec_out.shape[-2], dec_out.shape[-1]))
        dec_out = dec_out.permute(0, 1, 3, 2).contiguous()

        # 通过输出投影层将Decoder输出投影到预测维度
        dec_out = self.output_projection(dec_out[:, :, :, -self.patch_nums:])
        # 调整输出维度顺序
        dec_out = dec_out.permute(0, 2, 1).contiguous()

        # # 对输出进行反归一化处理
        # dec_out = self.normalize_layers(dec_out, 'denorm')

        dec_out_flat = dec_out.view(B, -1)
        # dec_out_flat = dec_out_flat.to(torch.bfloat16)
        # dec_out = self.linear_layer(dec_out_flat)
        # dec_out = dec_out[:, 0]
        # dec_out = dec_out.to(torch.float)
        print(dec_out_flat.shape)

        # 返回最终的预测输出
        return dec_out_flat.to(torch.float)
        '''

    def calcute_lags(self, x_enc):
        q_fft = torch.fft.rfft(x_enc.permute(0, 2, 1).contiguous(), dim=-1)
        k_fft = torch.fft.rfft(x_enc.permute(0, 2, 1).contiguous(), dim=-1)
        res = q_fft * torch.conj(k_fft)
        corr = torch.fft.irfft(res, dim=-1)
        mean_value = torch.mean(corr, dim=1)
        _, lags = torch.topk(mean_value, self.top_k, dim=-1)
        return lags


class ReprogrammingLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_keys=None, d_llm=None, attention_dropout=0.1):
        super(ReprogrammingLayer, self).__init__()

        d_keys = d_keys or (d_model // n_heads)

        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_llm, d_keys * n_heads)
        self.value_projection = nn.Linear(d_llm, d_keys * n_heads)
        self.out_projection = nn.Linear(d_keys * n_heads, d_llm)
        self.n_heads = n_heads
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, target_embedding, source_embedding, value_embedding):
        B, L, _ = target_embedding.shape
        S, _ = source_embedding.shape
        H = self.n_heads

        target_embedding = self.query_projection(target_embedding).view(B, L, H, -1)
        source_embedding = self.key_projection(source_embedding).view(S, H, -1)
        value_embedding = self.value_projection(value_embedding).view(S, H, -1)

        out = self.reprogramming(target_embedding, source_embedding, value_embedding)

        out = out.reshape(B, L, -1)

        return self.out_projection(out)

    def reprogramming(self, target_embedding, source_embedding, value_embedding):
        B, L, H, E = target_embedding.shape

        scale = 1. / sqrt(E)

        scores = torch.einsum("blhe,she->bhls", target_embedding, source_embedding)

        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        reprogramming_embedding = torch.einsum("bhls,she->blhe", A, value_embedding)

        return reprogramming_embedding
