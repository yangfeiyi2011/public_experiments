import torch

from data_provider.data_loader import Dataset_ETT_hour, Dataset_ETT_minute, Dataset_Custom, Dataset_M4, Dataset_NASA, \
    Dataset_Test_NASA, Dataset_NASA_FROM_LSTM, Dataset_CALCE
from torch.utils.data import DataLoader
from data_provider.cacle_data import CACLEData,NASAData
import numpy as np

data_dict = {
    'ETTh1': Dataset_ETT_hour,
    'ETTh2': Dataset_ETT_hour,
    'ETTm1': Dataset_ETT_minute,
    'ETTm2': Dataset_ETT_minute,
    'ECL': Dataset_Custom,
    'Traffic': Dataset_Custom,
    'Weather': Dataset_Custom,
    'm4': Dataset_M4,
    'NASA': Dataset_NASA,
    'NASA_Test': Dataset_Test_NASA,
    'NASA_FROM_LSTM': Dataset_NASA_FROM_LSTM,
    'CALCE': Dataset_CALCE
}


# 自定义填充函数，使用前一个样本的最后一个值进行填充
def collate_fn(batch):
    max_len = max(len(item) for item in batch)

    padded_batch = []
    for i, item in enumerate(batch):
        if len(item) < max_len:
            # 如果是第一个样本，用它自己最后一个值填充
            if i == 0:
                fill_value = item[-1]
            else:
                # 用前一个样本的最后一个值填充
                fill_value = batch[i - 1][-1]
            # 使用前一个样本的最后一个值进行填充
            padded_item = torch.cat([item, torch.full((max_len - len(item),), fill_value)])
        else:
            padded_item = item
        padded_batch.append(padded_item)

    return torch.stack(padded_batch)


def data_provider(args, flag):
    Data = data_dict[args.data]
    timeenc = 0 if args.embed != 'timeF' else 1
    percent = args.percent

    if flag == 'test':
        shuffle_flag = False
        drop_last = True
        batch_size = args.batch_size
        freq = args.freq
    else:
        shuffle_flag = True
        drop_last = True
        batch_size = args.batch_size
        freq = args.freq

    if args.data == 'm4':
        drop_last = False
        data_set = Data(
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag,
            size=[args.seq_len, args.label_len, args.pred_len],
            features=args.features,
            target=args.target,
            timeenc=timeenc,
            freq=freq,
            seasonal_patterns=args.seasonal_patterns
        )
    else:
        data_set = Data(
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag,
            size=[args.seq_len, args.label_len, args.pred_len],
            features=args.features,
            target=args.target,
            timeenc=timeenc,
            freq=freq,
            percent=percent,
            seasonal_patterns=args.seasonal_patterns
        )
    data_loader = DataLoader(
        data_set,
        batch_size=batch_size,
        shuffle=shuffle_flag,
        num_workers=args.num_workers,
        drop_last=drop_last)
    return data_set, data_loader


def data_provider_KAN(args, train_name='CS2_35', test_name='CS2_35', flag='before'):
    dataset = {}
    # data = CACLEData()
    data = NASAData()
    names = ['CS2_35', 'CS2_36', 'CS2_37', 'CS2_38']
    train_x, train_y ,test_x, test_y = None, None, None, None
    origin_capacity = data.get_data_all(names)[train_name]['capacity']
    if flag == 'before':
        train_x, train_y, test_x, test_y, pre_index, train_cycle_x, train_cycle_y, test_cycle_x, test_cycle_y = (
            data.get_train_test(data.get_data_all(names), train_name, test_name, args.seq_len, args.label_len,
                                args.pred_len))
    elif flag == 'all':
        # 该模式下训练数据与测试数据均为同一个电池的所有数据
        train_x, train_y, train_cycle_x, train_cycle_y, test_x, test_y, pre_index, test_cycle_x, test_cycle_y = (
            data.get_kan_llm_test(data.get_data_all(names), test_name, args.seq_len, args.label_len, args.pred_len))
    else:
        train_x, train_y, test_x, test_y, pre_index, train_cycle_x, train_cycle_y, test_cycle_x, test_cycle_y = (
            data.rul_train_test(data.get_data_all(names), train_name, test_name, args.seq_len, args.label_len,
                                args.pred_len))
    dataset['train_input'] = train_x
    dataset['train_label'] = train_y
    dataset['test_input'] = test_x
    dataset['test_label'] = test_y
    dataset['pre_index'] = pre_index
    dataset['train_cycle_x'] = train_cycle_x
    dataset['train_cycle_y'] = train_cycle_y
    dataset['test_cycle_x'] = test_cycle_x
    dataset['test_cycle_y'] = test_cycle_y
    dataset['prediction1'] = data.get_data_all(names)[test_name][['indirect_peak_IC', 'SoH', 'indirect_d_peak_IC']].values
    dataset['llm_predict'] = data.get_data_all(names)[test_name][['c_voltage_mean', 'c_voltage_std', 'd_voltage_mean', 'd_voltage_std',
                                                                   'indirect_peak_IC', 'SoH', 'indirect_d_peak_IC']].values
    dataset['input'] = data.get_data_all(names)[test_name][['c_voltage_mean', 'c_voltage_std', 'd_voltage_mean', 'd_voltage_std']].values
    return dataset
