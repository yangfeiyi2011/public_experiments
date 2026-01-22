import csv
import logging
import os
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler

from data_provider.nasa_random_data import NasaRandomizedData
from data_provider.cacle_data import CACLEData, NASAData
from data_provider.prepare_rul_data import RulHandler
from utils.timefeatures import time_features
from data_provider.m4 import M4Dataset, M4Meta
import warnings
import scipy.io as scio
import datetime
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')


class Dataset_ETT_hour(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, timeenc=0, freq='h', percent=100,
                 seasonal_patterns=None):
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.percent = percent
        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        # self.percent = percent
        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

        self.enc_in = self.data_x.shape[-1]
        self.tot_len = len(self.data_x) - self.seq_len - self.pred_len + 1

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))

        border1s = [0, 12 * 30 * 24 - self.seq_len, 12 * 30 * 24 + 4 * 30 * 24 - self.seq_len]
        border2s = [12 * 30 * 24, 12 * 30 * 24 + 4 * 30 * 24, 12 * 30 * 24 + 8 * 30 * 24]

        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.set_type == 0:
            border2 = (border2 - self.seq_len) * self.percent // 100 + self.seq_len

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        feat_id = index // self.tot_len
        s_begin = index % self.tot_len

        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len
        seq_x = self.data_x[s_begin:s_end, feat_id:feat_id + 1]
        seq_y = self.data_y[r_begin:r_end, feat_id:feat_id + 1]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return (len(self.data_x) - self.seq_len - self.pred_len + 1) * self.enc_in

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_ETT_minute(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='ETTm1.csv',
                 target='OT', scale=True, timeenc=0, freq='t', percent=100,
                 seasonal_patterns=None):
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.percent = percent
        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

        self.enc_in = self.data_x.shape[-1]
        self.tot_len = len(self.data_x) - self.seq_len - self.pred_len + 1

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))

        border1s = [0, 12 * 30 * 24 * 4 - self.seq_len, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4 - self.seq_len]
        border2s = [12 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 8 * 30 * 24 * 4]

        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.set_type == 0:
            border2 = (border2 - self.seq_len) * self.percent // 100 + self.seq_len

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            df_stamp['minute'] = df_stamp.date.apply(lambda row: row.minute, 1)
            df_stamp['minute'] = df_stamp.minute.map(lambda x: x // 15)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        feat_id = index // self.tot_len
        s_begin = index % self.tot_len

        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len
        seq_x = self.data_x[s_begin:s_end, feat_id:feat_id + 1]
        seq_y = self.data_y[r_begin:r_end, feat_id:feat_id + 1]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return (len(self.data_x) - self.seq_len - self.pred_len + 1) * self.enc_in

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_Custom(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, timeenc=0, freq='h', percent=100,
                 seasonal_patterns=None):
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
        self.percent = percent

        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

        self.enc_in = self.data_x.shape[-1]
        self.tot_len = len(self.data_x) - self.seq_len - self.pred_len + 1

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))

        '''
        df_raw.columns: ['date', ...(other features), target feature]
        '''
        cols = list(df_raw.columns)
        cols.remove(self.target)
        cols.remove('date')
        df_raw = df_raw[['date'] + cols + [self.target]]
        num_train = int(len(df_raw) * 0.7)
        num_test = int(len(df_raw) * 0.2)
        num_vali = len(df_raw) - num_train - num_test
        border1s = [0, num_train - self.seq_len, len(df_raw) - num_test - self.seq_len]
        border2s = [num_train, num_train + num_vali, len(df_raw)]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.set_type == 0:
            border2 = (border2 - self.seq_len) * self.percent // 100 + self.seq_len

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        feat_id = index // self.tot_len
        s_begin = index % self.tot_len

        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len
        seq_x = self.data_x[s_begin:s_end, feat_id:feat_id + 1]
        seq_y = self.data_y[r_begin:r_end, feat_id:feat_id + 1]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return (len(self.data_x) - self.seq_len - self.pred_len + 1) * self.enc_in

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_M4(Dataset):
    def __init__(self, root_path, flag='pred', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=False, inverse=False, timeenc=0, freq='15min',
                 seasonal_patterns='Yearly'):
        self.features = features
        self.target = target
        self.scale = scale
        self.inverse = inverse
        self.timeenc = timeenc
        self.root_path = root_path

        self.seq_len = size[0]
        self.label_len = size[1]
        self.pred_len = size[2]

        self.seasonal_patterns = seasonal_patterns
        self.history_size = M4Meta.history_size[seasonal_patterns]
        self.window_sampling_limit = int(self.history_size * self.pred_len)
        self.flag = flag

        self.__read_data__()

    def __read_data__(self):
        # M4Dataset.initialize()
        if self.flag == 'train':
            dataset = M4Dataset.load(training=True, dataset_file=self.root_path)
        else:
            dataset = M4Dataset.load(training=False, dataset_file=self.root_path)
        training_values = np.array(
            [v[~np.isnan(v)] for v in
             dataset.values[dataset.groups == self.seasonal_patterns]])  # split different frequencies
        self.ids = np.array([i for i in dataset.ids[dataset.groups == self.seasonal_patterns]])
        self.timeseries = [ts for ts in training_values]

    def __getitem__(self, index):
        insample = np.zeros((self.seq_len, 1))
        insample_mask = np.zeros((self.seq_len, 1))
        outsample = np.zeros((self.pred_len + self.label_len, 1))
        outsample_mask = np.zeros((self.pred_len + self.label_len, 1))  # m4 dataset

        sampled_timeseries = self.timeseries[index]
        cut_point = np.random.randint(low=max(1, len(sampled_timeseries) - self.window_sampling_limit),
                                      high=len(sampled_timeseries),
                                      size=1)[0]

        insample_window = sampled_timeseries[max(0, cut_point - self.seq_len):cut_point]
        insample[-len(insample_window):, 0] = insample_window
        insample_mask[-len(insample_window):, 0] = 1.0
        outsample_window = sampled_timeseries[
                           cut_point - self.label_len:min(len(sampled_timeseries), cut_point + self.pred_len)]
        outsample[:len(outsample_window), 0] = outsample_window
        outsample_mask[:len(outsample_window), 0] = 1.0
        return insample, outsample, insample_mask, outsample_mask

    def __len__(self):
        return len(self.timeseries)

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)

    def last_insample_window(self):
        """
        The last window of insample size of all timeseries.
        This function does not support batching and does not reshuffle timeseries.

        :return: Last insample window of all timeseries. Shape "timeseries, insample size"
        """
        insample = np.zeros((len(self.timeseries), self.seq_len))
        insample_mask = np.zeros((len(self.timeseries), self.seq_len))
        for i, ts in enumerate(self.timeseries):
            ts_last_window = ts[-self.seq_len:]
            insample[i, -len(ts):] = ts_last_window
            insample_mask[i, -len(ts):] = 1.0
        return insample, insample_mask


# class Dataset_NASA(Dataset):
#     def __init__(self, root_path, flag='train', size=None,
#                  features='S', data_path='B0005.mat',
#                  target='OT', scale=True, timeenc=0, freq='h', percent=100,
#                  seasonal_patterns=None):
#         if size == None:
#             self.seq_len = 24 * 4 * 4
#             self.label_len = 24 * 4
#             self.pred_len = 24 * 4
#         else:
#             '''
#                 --seq_len
#                 512
#                 --label_len
#                 48
#                 --pred_len
#                 96
#             '''
#             self.seq_len = size[0]
#             self.label_len = size[1]
#             self.pred_len = size[2]
#         # init
#         assert flag in ['train', 'test', 'val']
#         type_map = {'train': 0, 'val': 1, 'test': 2}
#         self.set_type = type_map[flag]
#
#         self.features = features
#         self.target = target
#         self.scale = scale
#         self.timeenc = timeenc
#         self.freq = freq
#         self.percent = percent
#
#         self.root_path = root_path
#         self.data_path = data_path
#         self.__read_data__()
#
#         self.enc_in = self.data_x.shape[-1]
#         self.tot_len = len(self.data_x) - self.seq_len - self.pred_len + 1
#
#     def deal_nasa_data(self, data, name):
#         # mat_name = self.data_path.split('.')[0]
#         cycle = data[name]['cycle'][0][0]
#         # 获取cycle的长度
#         steps = cycle.size
#         data = []
#
#         # 遍历cycle数组
#         for i in range(steps):
#             dir = {}
#             item = cycle[0][i]
#             dir['type'] = item[0]
#             dir['ambient_temperature'] = item[1]
#             dir['time'] = item[2]
#             dir['data'] = item[3]
#             data.append(dir)
#         '''
#         df_raw.columns: ['date', ...(other features), target feature]
#         '''
#         list_raw = []
#         for item in data:
#             if item['type'] == 'discharge':
#                 item_data = item['data'][0][0]
#                 item_time = item['time']
#                 # 将数组中的每个元素转换为整数形式，并使用列表推导式
#                 integer_parts = [int(x) for x in item_time[0]]
#                 # 创建一个初始日期时间
#                 start_datetime = datetime.datetime(*integer_parts[:6])
#                 item_capacity = item['data'][0][0][-1][0][0]
#                 for index in range(len(item_data[0][0])):
#                     sub_list = []
#                     # 第一列time
#                     # 定义要加的秒数
#                     additional_seconds = item_data[5][0][index]
#                     # 将秒数转换为 timedelta 对象
#                     additional_timedelta = datetime.timedelta(seconds=additional_seconds)
#                     # 加上秒数
#                     new_datetime = start_datetime + additional_timedelta
#                     # 使用 strftime 方法格式化日期时间2016-07-01 02:00:00
#                     formatted_datetime = new_datetime.strftime('%Y-%m-%d %H:%M:%S')
#                     sub_list.append(formatted_datetime)
#                     # 第二列Voltage_measured
#                     sub_list.append(item_data[0][0][index])
#                     # 第三列Current_measured
#                     sub_list.append(item_data[1][0][index])
#                     # 第四列Temperature_measured
#                     sub_list.append(item_data[2][0][index])
#                     # 第五列Current_load
#                     sub_list.append(item_data[3][0][index])
#                     # 第六列Voltage_load
#                     sub_list.append(item_data[4][0][index])
#                     # 第七列capacity
#                     sub_list.append(item_capacity)
#                     list_raw.append(sub_list)
#
#         return list_raw
#
#     def __read_data__(self):
#         self.scaler = StandardScaler()
#         data5 = scio.loadmat(os.path.join(self.root_path, self.data_path))
#         data6 = scio.loadmat(os.path.join(self.root_path, 'B0006.mat'))
#         data7 = scio.loadmat(os.path.join(self.root_path, 'B0007.mat'))
#         list_raw5 = self.deal_nasa_data(data5, 'B0005')
#         list_raw6 = self.deal_nasa_data(data6, 'B0006')
#         list_raw7 = self.deal_nasa_data(data7, 'B0007')
#         list_raw = list_raw5 + list_raw6 + list_raw7
#
#         df_raw = pd.DataFrame(list_raw)
#         # 将第一列的列头设置为 "Date",最后一列设置为"OT"
#         df_raw.rename(columns={df_raw.columns[0]: "date"}, inplace=True)
#         # 重置剩余列的列名，从0开始
#         df_raw.columns = ["date"] + [f"{i}" for i in range(len(df_raw.columns) - 1)]
#         df_raw.rename(columns={df_raw.columns[-1]: "OT"}, inplace=True)
#         num_train = int(len(df_raw) * 0.7)
#         num_test = int(len(df_raw) * 0.1)
#         num_vali = len(df_raw) - num_train - num_test
#         border1s = [0, num_train - self.seq_len, len(df_raw) - num_test - self.seq_len]
#         border2s = [num_train, num_train + num_vali, len(df_raw)]
#         border1 = border1s[self.set_type]
#         border2 = border2s[self.set_type]
#
#         if self.set_type == 0:
#             border2 = (border2 - self.seq_len) * self.percent // 100 + self.seq_len
#
#         if self.features == 'M' or self.features == 'MS':
#             cols_data = df_raw.columns[1:]
#             df_data = df_raw[cols_data]
#         elif self.features == 'S':
#             df_data = df_raw[[self.target]]
#
#         if self.scale:
#             train_data = df_data[border1s[0]:border2s[0]]
#             self.scaler.fit(train_data.values)
#             data = self.scaler.transform(df_data.values)
#         else:
#             data = df_data.values
#
#         df_stamp = df_raw[['date']][border1:border2]
#         df_stamp['date'] = pd.to_datetime(df_stamp.date)
#         if self.timeenc == 0:
#             df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
#             df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
#             df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
#             df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
#             data_stamp = df_stamp.drop(['date'], 1).values
#         elif self.timeenc == 1:
#             data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
#             data_stamp = data_stamp.transpose(1, 0)
#
#         self.data_x = data[border1:border2]
#         self.data_y = data[border1:border2]
#         self.data_stamp = data_stamp
#
#     def __getitem__(self, index):
#         feat_id = index // self.tot_len
#         s_begin = index % self.tot_len
#
#         s_end = s_begin + self.seq_len
#         r_begin = s_end - self.label_len
#         r_end = r_begin + self.label_len + self.pred_len
#         seq_x = self.data_x[s_begin:s_end, feat_id:feat_id + 1]
#         seq_y = self.data_y[r_begin:r_end, feat_id:feat_id + 1]
#         seq_x_mark = self.data_stamp[s_begin:s_end]
#         seq_y_mark = self.data_stamp[r_begin:r_end]
#
#         return seq_x, seq_y, seq_x_mark, seq_y_mark
#
#     def __len__(self):
#         return (len(self.data_x) - self.seq_len - self.pred_len + 1) * self.enc_in
#
#     def inverse_transform(self, data):
#         return self.scaler.inverse_transform(data)


class Dataset_NASA_FROM_LSTM(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='[B0005.mat,B0006.mat, B0007.mat, B0018.mat]',
                 target='OT', scale=True, timeenc=0, freq='h', percent=100,
                 seasonal_patterns=None):
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            '''
                --seq_len
                512
                --label_len
                48
                --pred_len
                96
            '''
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
        self.percent = percent

        self.root_path = root_path
        self.data_path = data_path.split('/')

        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        self.x_norm = None
        self.y_norm = None

        self.__read_data__()
        self.enc_in = self.data_x.shape[-1]
        # self.tot_len = len(self.data_x) - self.seq_len - self.pred_len + 1
        self.tot_len = self.__len__()

    def __read_data__(self):
        data = NasaRandomizedData()

        # (train_x, train_y_soh, test_x, test_y_soh,
        #  train_battery_range, test_battery_range,
        #  time_train, time_test, time_stamp_train, time_stamp_test,
        #  current_train, current_test) = data.get_discharge_whole_cycle_future(
        #     self.data_path[:3], self.data_path[-1:])
        capacities = data.get_capacity(self.data_path)
        test_capacities = data.get_capacity(self.data_path[-1:])
        # self.logger.info(f"train_x's shape: {train_x.shape}")
        # self.logger.info(f"train_x_0 is: {test_x[0,:,0]}")
        # self.logger.info(f"test_x's shape: {test_x.shape}")
        rul_handler = RulHandler()
        CAPACITY_THRESHOLDS = [1.401204, 1.4097, 1.5032]
        NOMINAL_CAPACITY = [1.856487420818157, 2.035337591005598, 1.891052295390790]
        N_CYCLE = 50
        WARMUP_TRAIN = 15
        WARMUP_TEST = 30
        # train_y = rul_handler.prepare_y_future(self.data_path[:3], train_battery_range, train_y_soh, current_train,
        #                                        time_train,
        #                                        CAPACITY_THRESHOLDS, capacity=NOMINAL_CAPACITY)
        # self.logger.info(f"train_y's shape: {train_y.shape}")
        #
        # test_y = rul_handler.prepare_y_future(self.data_path[-1], test_battery_range, test_y_soh, current_test,
        #                                       time_test,
        #                                       CAPACITY_THRESHOLDS, capacity=NOMINAL_CAPACITY)
        # self.logger.info(f"test_y's shape: {test_y.shape}")
        # train_x, train_y, train_battery_range, train_y_soh = rul_handler.limit_zeros(train_x, train_y,
        #                                                                              train_battery_range,
        #                                                                              train_y_soh)
        # test_x, test_y, test_battery_range, test_y_soh = rul_handler.limit_zeros(test_x, test_y, test_battery_range,
        #                                                                          test_y_soh)
        with open('train_y.csv', 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerows(capacities)
        '''
        使用capacity作为训练的输入和输出
        以一个时间框为x，则以移步下一个时间步的时间框为y
        '''
        battery_num = 3
        current_capacity = capacities[battery_num]
        train_x, train_y, cycle_x, cycle_y = rul_handler.alone_capacity_windows(current_capacity)
        cut_off = int(len(train_x)/2)
        if self.set_type == 0:
            self.data_x = train_x[:cut_off]
            self.data_y = train_y[:cut_off]
            self.cycle_x = cycle_x[:cut_off]
            self.cycle_y = cycle_y[:cut_off]
        else:
            self.data_x = train_x[cut_off:]
            self.data_y = train_y[cut_off:]
            self.cycle_x = cycle_x[cut_off:]
            self.cycle_y = cycle_y[cut_off:]
        '''
        使用测量的U I T作为训练的输入，Capacity作为输出
        
        # train_x_changed, test_x_changed = rul_handler.compress_cycle(train_x, test_x)
        train_x = rul_handler.down_sample(train_x,time_stamp_train)

        # self.x_norm = rul_handler.Normalization()
        # train_x, test_x = self.x_norm.fit_and_normalize(train_x, test_x)
        #
        # train_x_changed = rul_handler.battery_life_to_time_series(train_x_changed, N_CYCLE, train_battery_range)
        # test_x_changed = rul_handler.battery_life_to_time_series(test_x_changed, N_CYCLE, test_battery_range)
        #
        # train_x, train_y, train_battery_range, train_y_soh = rul_handler.delete_initial(train_x, train_y,
        #                                                                                 train_battery_range,
        #                                                                                 train_y_soh,
        #                                                                                 WARMUP_TRAIN)
        # test_x, test_y, test_battery_range, test_y_soh = rul_handler.delete_initial(test_x, test_y, test_battery_range,
        #                                                                             test_y_soh, WARMUP_TEST)
        #
        train_x, train_y, train_battery_range, train_y_soh = rul_handler.limit_zeros(train_x, train_y,
                                                                                     train_battery_range,
                                                                                     train_y_soh)
        test_x, test_y, test_battery_range, test_y_soh = rul_handler.limit_zeros(test_x, test_y, test_battery_range,
                                                                                 test_y_soh)
        # train_x_changed, _, _, _ = rul_handler.limit_zeros(train_x_changed, train_y,
        #                                                    train_battery_range,
        #                                                    train_y_soh)
        # test_x_changed, _, _, _ = rul_handler.limit_zeros(test_x_changed, test_y, test_battery_range,
        #                                                   test_y_soh)

        # first one is SOH, we keep only RUL
        train_y = train_y[:, 1]
        test_y = test_y[:, 1]

        # with open('train_x_567.csv', 'w', newline='') as f:
        #     writer = csv.writer(f)
        #     writer.writerows(train_x)

        # self.y_norm = rul_handler.Normalization()
        # train_y, test_y = self.y_norm.fit_and_normalize(train_y, test_y)
        '''
        '''读取单个电池的数据，以前50%作为训练集，后50%作为测试集
        self.battery_index = train_battery_index
        # 设置#号电池
        num_battery = 6
        start_index = self.battery_index[num_battery - 6]
        # start_index = 0
        self.cutoffpoint = int((train_battery_index[num_battery - 5] - train_battery_index[num_battery - 6]) / 2
                               + train_battery_index[num_battery - 6])
        # self.cutoffpoint = int(train_battery_index[0]/2)
        end_index = self.battery_index[num_battery - 5]

        self.origin_cap = capacities[num_battery - 5]
        if self.set_type == 0:
            # self.data_x = train_x[start_index:self.cutoffpoint]
            # self.data_y = train_y[start_index:self.cutoffpoint]
            self.data_x = train_x
            self.data_y = train_y
        else:
            # self.data_x = train_x[self.cutoffpoint:end_index]
            # self.data_y = train_y[self.cutoffpoint:end_index]
            self.data_x = test_x
            self.data_y = test_y
        '''
        '''
        1.将电池56718号的数据都读取出来，其中，将所有电池的前50%的数据作为训练集，后50%的数据作为测试集
        2.将电池567作为训练集，18号作为测试集
        上面的变量train_x是所有数据的切片结果
        '''
        # self.battery_index = train_battery_index
        # train_battery_index.insert(0, 0)
        # list_x = []
        # list_y = []
        # list_cycle_x = []
        # list_cycle_y = []
        # for index in range(len(train_battery_index) - 1):
        #     current_battery = train_x[train_battery_index[index]:train_battery_index[index + 1]]
        #     current_battery_cycle = cycle_x[train_battery_index[index]:train_battery_index[index + 1]]
        #     if self.set_type == 0:
        #         list_x.append(current_battery[0:int(len(current_battery) / 2)])
        #         list_y.append(current_battery[1:int(len(current_battery) / 2) + 1])
        #         list_cycle_x.append(current_battery_cycle[0:int(len(current_battery) / 2)])
        #         list_cycle_y.append(current_battery_cycle[1:int(len(current_battery) / 2) + 1])
        #     else:
        #         list_x.append(current_battery[int(len(current_battery) / 2):len(current_battery) - 1])
        #         list_y.append(current_battery[int(len(current_battery) / 2) + 1:])
        #         list_cycle_x.append(current_battery_cycle[int(len(current_battery) / 2):len(current_battery) - 1])
        #         list_cycle_y.append(current_battery_cycle[int(len(current_battery) / 2) + 1:])
        # if self.set_type == 0:
        #     list_x.append(train_x[0:train_battery_index[3]])
        #     list_y.append(train_y[0:train_battery_index[3]])
        # else:
        #     list_x.append(train_x[train_battery_index[3]:train_battery_index[4]])
        #     list_y.append(train_y[train_battery_index[3]:train_battery_index[4]])
        # battery_num代表NASA四个电池，从0到3
        # battery_num = 3
        # self.data_x = np.array(list_x[battery_num])
        # self.data_y = np.array(list_y[battery_num])
        # self.cycle_x = np.array(list_cycle_x[battery_num])[:, :, np.newaxis]
        # self.cycle_y = np.array(list_cycle_y[battery_num])[:, :, np.newaxis]
        # self.data_x = np.concatenate(list_x, axis=0)
        # self.cycle_x = cycle_x[:, :, np.newaxis]
        # self.cycle_y = cycle_y[:, :, np.newaxis]
        # self.data_y = np.concatenate(list_y, axis=0)

    def __getitem__(self, index):
        # if index >= len(self.data_x):
        #     return self.data_x[-1], self.data_y[-1], self.data_x[-1], index
        return self.data_x[index], self.data_y[index], self.cycle_x[index], self.cycle_y[index]
        # if self.set_type == 0:
        #     return self.data_x[index], self.data_y[index], self.data_x[index], index
        # else:
        #     return (self.data_x[index], self.data_y[index], self.data_x[index], index * 3
        #             + (self.cutoffpoint - self.battery_index[0]) * 3 + 16)

    def __len__(self):
        # return len(self.data_x) if len(self.data_x) / 12 == 0 else int(len(self.data_x) / 12) * 12
        return len(self.data_x)
        # if self.set_type != 0:
        #     print(len(self.data_x))
        #     return len(self.data_x)
        # if len(self.data_x) / 12 == 0:
        #     return len(self.data_x)
        # else:
        #     return (int(len(self.data_x) / 12) + 1) * 12

    def inverse_transform(self, data):
        return self.y_norm.denormalize(data)


class Dataset_CALCE(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path=None,
                 target='OT', scale=True, timeenc=0, freq='h', percent=100,
                 seasonal_patterns=None):
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            '''
                --seq_len
                512
                --label_len
                48
                --pred_len
                96
            '''
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
        self.percent = percent

        self.root_path = root_path
        self.data_path = ['CS2_35', 'CS2_36', 'CS2_37', 'CS2_38']

        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        self.x_norm = None
        self.y_norm = None

        self.__read_data__()
        self.enc_in = self.data_x.shape[-1]
        # self.tot_len = len(self.data_x) - self.seq_len - self.pred_len + 1
        self.tot_len = self.__len__()

    def __read_data__(self):
        data = CACLEData()
        name = 'CS2_36'
        self.origin_capacity = data.get_data_all(self.data_path)[name]['capacity']

        # CC5 = data.get_data_all(self.data_path)['CS2_35']['d_voltage_std']
        # CC6 = data.get_data_all(self.data_path)['CS2_36']['d_voltage_std']
        # CC7 = data.get_data_all(self.data_path)['CS2_37']['d_voltage_std']
        # CC8 = data.get_data_all(self.data_path)['CS2_38']['d_voltage_std']
        # # 创建一个DataFrame来存储Series数据
        # df = pd.DataFrame({
        #     'CS2_35': CC5,
        #     'CS2_36': CC6,
        #     'CS2_37': CC7,
        #     'CS2_38': CC8
        # })
        # # 将DataFrame保存到CSV文件
        # df.to_csv('all_CS2_d_voltage_std.csv', index=False)
        # # 绘制折线图
        # df.plot()
        # # 保存图形到文件
        # plt.savefig('all_CS2_d_voltage_std.png')

        self.origin_input = data.get_data_all(self.data_path)[name][['c_voltage_mean', 'c_voltage_std',
                                                                     'd_voltage_mean', 'd_voltage_std',
                                                                     'indirect_peak_IC', 'SoH',
                                                                     'indirect_d_peak_IC']].values
        train_x, train_y, test_x, test_y, self.pre_index, train_cycle_x, train_cycle_y, test_cycle_x, test_cycle_y = (
            data.llm_train_test(data.get_data_all(self.data_path), name, self.seq_len, self.label_len, self.pred_len))
        if self.set_type == 0:
            # self.data_x, self.data_y = (train_x.reshape(train_x.shape[0], train_x.shape[1], 4),
            #                             train_y.reshape(train_y.shape[0], train_y.shape[1], 3))
            # self.cycle_x, self.cycle_y = (train_cycle_x.reshape(train_cycle_x.shape[0], train_cycle_x.shape[1],1),
            #                               train_cycle_y.reshape(train_cycle_y.shape[0], train_cycle_y.shape[1],1))
            self.data_x, self.data_y = (train_x, train_y)
            self.cycle_x, self.cycle_y = (train_cycle_x, train_cycle_y)
        else:
            # self.data_x, self.data_y = (test_x.reshape(test_x.shape[0], test_x.shape[1], 4),
            #                             test_y.reshape(test_y.shape[0], test_y.shape[1], 3))
            # self.cycle_x, self.cycle_y = (test_cycle_x.reshape(test_cycle_x.shape[0], test_cycle_x.shape[1],1),
            #                               test_cycle_y.reshape(test_cycle_y.shape[0], test_cycle_y.shape[1],1))
            self.data_x, self.data_y = (test_x[::16], test_y[::16])
            self.cycle_x, self.cycle_y = (test_cycle_x[::16], test_cycle_y[::16])

    def __getitem__(self, index):
        # if index >= len(self.data_x):
        #     return self.data_x[-1], self.data_y[-1], self.data_x[-1], index
        if len(self.data_x) % 6 != 0 and index > int(len(self.data_x) / 6) * 6:
            index = int(len(self.data_x) / 6) * 6
        return self.data_x[index], self.data_y[index], self.cycle_x[index], self.cycle_y[index]
        # if self.set_type == 0:
        #     return self.data_x[index], self.data_y[index], self.data_x[index], index
        # else:
        #     return (self.data_x[index], self.data_y[index], self.data_x[index], index * 3
        #             + (self.cutoffpoint - self.battery_index[0]) * 3 + 16)

    def __len__(self):
        return len(self.data_x) if len(self.data_x) / 6 == 0 else int(len(self.data_x) / 6) * 6
        # return len(self.data_x)
        # if self.set_type != 0:
        #     print(len(self.data_x))
        #     return len(self.data_x)
        # if len(self.data_x) / 12 == 0:
        #     return len(self.data_x)
        # else:
        #     return (int(len(self.data_x) / 12) + 1) * 12

    def inverse_transform(self, data):
        return self.y_norm.denormalize(data)

class Dataset_NASA(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path=None,
                 target='OT', scale=True, timeenc=0, freq='h', percent=100,
                 seasonal_patterns=None):
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            '''
                --seq_len
                512
                --label_len
                48
                --pred_len
                96
            '''
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
        self.percent = percent

        self.root_path = root_path
        self.data_path = ['CS2_35', 'CS2_36', 'CS2_37', 'CS2_38']

        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        self.x_norm = None
        self.y_norm = None

        self.__read_data__()
        self.enc_in = self.data_x.shape[-1]
        # self.tot_len = len(self.data_x) - self.seq_len - self.pred_len + 1
        self.tot_len = self.__len__()

    def __read_data__(self):
        data = NASAData()
        name = 'CS2_35'
        self.origin_capacity = data.get_data_all(self.data_path)[name]['capacity']
        self.origin_input = data.get_data_all(self.data_path)[name][['c_voltage_mean', 'c_voltage_std',
                                                                     'd_voltage_mean', 'd_voltage_std',
                                                                     'indirect_peak_IC', 'SoH',
                                                                     'indirect_d_peak_IC']].values
        train_x, train_y, test_x, test_y, self.pre_index, train_cycle_x, train_cycle_y, test_cycle_x, test_cycle_y = (
            data.llm_train_test(data.get_data_all(self.data_path), name, self.seq_len, self.label_len, self.pred_len))
        if self.set_type == 0:
            # self.data_x, self.data_y = (train_x.reshape(train_x.shape[0], train_x.shape[1], 4),
            #                             train_y.reshape(train_y.shape[0], train_y.shape[1], 3))
            # self.cycle_x, self.cycle_y = (train_cycle_x.reshape(train_cycle_x.shape[0], train_cycle_x.shape[1],1),
            #                               train_cycle_y.reshape(train_cycle_y.shape[0], train_cycle_y.shape[1],1))
            self.data_x, self.data_y = (train_x, train_y)
            self.cycle_x, self.cycle_y = (train_cycle_x, train_cycle_y)
        else:
            # self.data_x, self.data_y = (test_x.reshape(test_x.shape[0], test_x.shape[1], 4),
            #                             test_y.reshape(test_y.shape[0], test_y.shape[1], 3))
            # self.cycle_x, self.cycle_y = (test_cycle_x.reshape(test_cycle_x.shape[0], test_cycle_x.shape[1],1),
            #                               test_cycle_y.reshape(test_cycle_y.shape[0], test_cycle_y.shape[1],1))
            self.data_x, self.data_y = (test_x[::16], test_y[::16])
            self.cycle_x, self.cycle_y = (test_cycle_x[::16], test_cycle_y[::16])

    def __getitem__(self, index):
        if len(self.data_x) % 4 != 0 and index > int(len(self.data_x) / 4) * 4:
            index = int(len(self.data_x) / 4) * 4
        return self.data_x[index], self.data_y[index], self.cycle_x[index], self.cycle_y[index]
    def __len__(self):
        return len(self.data_x) if len(self.data_x) / 4 == 0 else int(len(self.data_x) / 4) * 4

    def inverse_transform(self, data):
        return self.y_norm.denormalize(data)


class Dataset_Test_NASA(Dataset):
    def __init__(self, root_path, size=None,
                 features='S', data_path='B00018.mat',
                 target='OT', scale=True, timeenc=0, freq='h', percent=100,
                 seasonal_patterns=None):
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            '''
                --seq_len
                512
                --label_len
                48
                --pred_len
                96
            '''
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
        self.percent = percent

        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

        self.enc_in = self.data_x.shape[-1]
        self.tot_len = len(self.data_x) - self.seq_len - self.pred_len + 1

    def deal_nasa_data(self, data, name):
        cycle = data[name]['cycle'][0][0]
        # 获取cycle的长度
        steps = cycle.size
        data = []

        # 遍历cycle数组
        for i in range(steps):
            dir = {}
            item = cycle[0][i]
            dir['type'] = item[0]
            dir['ambient_temperature'] = item[1]
            dir['time'] = item[2]
            dir['data'] = item[3]
            data.append(dir)
        '''
        df_raw.columns: ['date', ...(other features), target feature]
        '''
        list_raw = []
        for item in data:
            if item['type'] == 'discharge':
                item_data = item['data'][0][0]
                item_time = item['time']
                # 将数组中的每个元素转换为整数形式，并使用列表推导式
                integer_parts = [int(x) for x in item_time[0]]
                # 创建一个初始日期时间
                start_datetime = datetime.datetime(*integer_parts[:6])
                item_capacity = item['data'][0][0][-1][0][0]
                for index in range(len(item_data[0][0])):
                    sub_list = []
                    # 第一列time
                    # 定义要加的秒数
                    additional_seconds = item_data[5][0][index]
                    # 将秒数转换为 timedelta 对象
                    additional_timedelta = datetime.timedelta(seconds=additional_seconds)
                    # 加上秒数
                    new_datetime = start_datetime + additional_timedelta
                    # 使用 strftime 方法格式化日期时间2016-07-01 02:00:00
                    formatted_datetime = new_datetime.strftime('%Y-%m-%d %H:%M:%S')
                    sub_list.append(formatted_datetime)
                    # 第二列Voltage_measured
                    sub_list.append(item_data[0][0][index])
                    # 第三列Current_measured
                    sub_list.append(item_data[1][0][index])
                    # 第四列Temperature_measured
                    sub_list.append(item_data[2][0][index])
                    # 第五列Current_load
                    sub_list.append(item_data[3][0][index])
                    # 第六列Voltage_load
                    sub_list.append(item_data[4][0][index])
                    # 第七列capacity
                    sub_list.append(item_capacity)
                    list_raw.append(sub_list)

        return list_raw

    def __read_data__(self):
        self.scaler = StandardScaler()
        data = scio.loadmat(os.path.join(self.root_path, self.data_path))
        list_raw = self.deal_nasa_data(data, 'B0018')
        df_raw = pd.DataFrame(list_raw)
        # 将第一列的列头设置为 "Date",最后一列设置为"OT"
        df_raw.rename(columns={df_raw.columns[0]: "date"}, inplace=True)
        # 重置剩余列的列名，从0开始
        df_raw.columns = ["date"] + [f"{i}" for i in range(len(df_raw.columns) - 1)]
        df_raw.rename(columns={df_raw.columns[-1]: "OT"}, inplace=True)

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            self.scaler.fit(df_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw[['date']]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data
        self.data_y = data
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        feat_id = index // self.tot_len
        s_begin = index % self.tot_len

        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len
        seq_x = self.data_x[s_begin:s_end, feat_id:feat_id + 1]
        seq_y = self.data_y[r_begin:r_end, feat_id:feat_id + 1]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return (len(self.data_x) - self.seq_len - self.pred_len + 1) * self.enc_in

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)
