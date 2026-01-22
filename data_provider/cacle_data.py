import glob
import os.path
import pickle
import scipy.io as sio
import os

import numpy as np
import pandas as pd
import logging
import plotly.graph_objects as go
import torch
from matplotlib import pyplot as plt
from scipy.stats import spearmanr
from sklearn.preprocessing import MinMaxScaler
from datetime import datetime, timedelta
import scipy.io
import copy
import threading
from scipy.signal import find_peaks, savgol_filter
from scipy.interpolate import interp1d
from scipy.fft import fft, ifft

from data_provider.prepare_rul_data import RulHandler

from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.multioutput import MultiOutputRegressor

DATA_PATH = 'dataset/CALCE/'
# DATA_PATH = 'dataset/nasa/'
NOMINAL_CAPACITY = 2.0
EPS = 1e-9


class CACLEData():
    def __init__(self, base_path="./"):
        self.pre_index = None
        self.path = base_path + DATA_PATH
        self.logger = logging.getLogger()

    def drop_outlier(self, array, count, bins):
        index = []
        range_ = np.arange(1, count, bins)
        for i in range_[:-1]:
            array_lim = array[i:i + bins]
            sigma = np.std(array_lim)
            mean = np.mean(array_lim)
            th_max, th_min = mean + sigma * 2, mean - sigma * 2
            idx = np.where((array_lim < th_max) & (array_lim > th_min))
            idx = idx[0] + i
            index.extend(list(idx))
        return np.array(index)

    def get_data_all(self, names):
        Battery = {}
        datas_path = 'dates.pkl'
        preloader_path = DATA_PATH + "/preloader/"
        test = False
        if os.path.exists(preloader_path + datas_path):
            with open(preloader_path + datas_path, 'rb') as f:
                Battery = pickle.load(f)
            if test:
                for name in names:
                    df_result = Battery[name]
                    # 最小二乘回归
                    # 提取特征和多个目标变量
                    X = df_result[['c_voltage_mean', 'c_voltage_std', 'd_voltage_mean', 'd_voltage_std']]  # 特征
                    y = df_result[['indirect_peak_IC', 'SoH', 'indirect_d_peak_IC']]  # 目标（多个）

                    # 扩展特征，使用二次多项式特征
                    poly = PolynomialFeatures(degree=2)
                    X_poly = poly.fit_transform(X)

                    # 创建线性回归模型
                    model = LinearRegression()

                    # 使用 MultiOutputRegressor 来处理多个目标回归
                    multi_output_model = MultiOutputRegressor(model)

                    # 拟合模型
                    multi_output_model.fit(X_poly, y)

                    # 获取回归系数和截距（对于线性回归，截距和回归系数是可以获取的）
                    print("回归系数 (y1, y2):", multi_output_model.estimators_[0].coef_,
                          multi_output_model.estimators_[1].coef_,
                          multi_output_model.estimators_[2].coef_)
                    print("截距 (y1, y2):", multi_output_model.estimators_[0].intercept_,
                          multi_output_model.estimators_[1].intercept_,
                          multi_output_model.estimators_[2].intercept_)

                    # 使用模型进行预测
                    y_pred = multi_output_model.predict(X_poly)

                    # 保存结果
                    # 使用np.savetxt保存为CSV文件
                    np.savetxt(preloader_path + name + 'PolynomialFeatures.csv', np.column_stack((y.values, y_pred)),
                               delimiter=',',
                               header='indirect_peak_IC,SoH,indirect_d_peak_IC,indirect_peak_IC_pred,SoH_pred,indirect_d_peak_IC_pred',
                               comments='')
        else:
            for name in names:
                # if name in ['CS2_36', 'CS2_37', 'CS2_38']:
                #     print(name + ' is pass!')
                #     continue
                print('Load Dataset ' + name + ' ...')
                path = glob.glob(DATA_PATH + name + '/*.xlsx')
                dates = []
                for p in path:
                    df = pd.read_excel(p, sheet_name=1)
                    print('Load ' + str(p) + ' ...')
                    dates.append(df['Date_Time'][0])
                idx = np.argsort(dates)
                path_sorted = np.array(path)[idx]
                # 用于存储所有 DataFrame 的列表
                dfs = []
                all_cycles = 0
                for p in path_sorted:
                    df = pd.read_excel(p, sheet_name=1)
                    cycles = list(set(df['Cycle_Index']))
                    # 如果 dfs 中已有 DataFrame，调整第二个及以后的 'Cycle_Index'
                    if dfs:
                        df['Cycle_Index'] = df['Cycle_Index'] + all_cycles
                    # 将 DataFrame 添加到列表中
                    dfs.append(df)
                    all_cycles = all_cycles + max(cycles)
                # 拼接所有 DataFrame
                result_df = pd.concat(dfs, ignore_index=True)
                with open(preloader_path + name + "_dataframe.pkl", 'wb') as f:
                    pickle.dump(result_df, f)

                # with open('CS2_38_dataframe.pkl', 'rb') as f:
                #     df = pickle.load(f)
                # specific_cycles = [10, 200, 400, 600, 800]
                # # 为每个特定周期绘制数据
                # discharge_capacities = []
                # for cycle in specific_cycles:
                #     # 筛选出当前循环周期的数据
                #     cycle_data = df[df['Cycle_Index'] == cycle]
                #     cycle_data = cycle_data[(cycle_data['Step_Index'] == 2) | (cycle_data['Step_Index'] == 4)]
                #     cycle_data['IC'] = (
                #             (cycle_data['Charge_Capacity(Ah)'].shift(-1) - cycle_data['Charge_Capacity(Ah)']) /
                #             (cycle_data['Voltage(V)'].shift(-1) - cycle_data['Voltage(V)']))
                #     cycle_data = cycle_data[(cycle_data['IC'] > 0) & (cycle_data['IC'] <= 5)]
                #     # cycle_data = cycle_data[
                #     #     (cycle_data['Voltage(V)'] >= 3.2) & (cycle_data['Voltage(V)'] <= 4.0)]
                #
                #     cycle_data['IC_smooth'] = cycle_data['IC'].rolling(window=5, center=True).mean()
                #     # 绘制 IC 与电压的关系
                #     plt.plot(cycle_data['Voltage(V)'], cycle_data['IC_smooth'], label=f'Cycle {cycle}')
                #     d_c = cycle_data['Current(A)']
                #     d_t = cycle_data['Test_Time(s)']
                #     time_diff = np.diff(list(d_t))
                #     d_c = np.array(list(d_c))[1:]
                #     discharge_capacity = time_diff * d_c / 3600  # Q = A*h
                #     discharge_capacity = [np.sum(discharge_capacity[:n]) for n in
                #                           range(discharge_capacity.shape[0])]
                #     discharge_capacities.append(-1 * discharge_capacity[-1])
                # print(discharge_capacities)
                # # 添加标签和标题
                # plt.xlabel('Voltage (V)')
                # plt.ylabel('IC (dQ/dV)')
                # plt.title('IC vs Voltage for different Cycles')
                # # 添加图例
                # plt.legend()
                # # 显示网格
                # plt.grid(True)
                # # 保存图像到文件
                # plt.savefig('IC_vs_Voltage_for_selected_cycles.png', dpi=300)

                count = 0
                discharge_capacities = []
                health_indicator = []
                indirect_peak_Vol = []
                indirect_peak_IC = []
                indirect_d_peak_Vol = []
                indirect_d_peak_IC = []
                indirect_peak_before_IC = []
                indirect_peak_after_IC = []
                c_voltage_mean = []
                c_voltage_std = []
                c_current_mean = []
                c_current_std = []
                d_voltage_mean = []
                d_voltage_std = []
                d_current_mean = []
                d_current_std = []
                internal_resistance = []
                CCCT = []
                CVCT = []
                battery_name = name + '_dataframe.pkl'
                with open(preloader_path + battery_name, 'rb') as f:
                    df = pickle.load(f)
                    print('Load ' + battery_name + ' ...')
                cycles = list(set(df['Cycle_Index']))

                for c in cycles:
                    df_lim = df[df['Cycle_Index'] == c]
                    # if c == 500:
                    #     # 绘制 IC 与电压的关系
                    #     plt.plot(df_sorted['Voltage(V)'], df_sorted['IC_smooth'], label=f'Cycle {c}')
                    #     plt.xlabel('Voltage (V)')
                    #     plt.ylabel('IC (dQ/dV)')
                    #     plt.title('IC vs Voltage for different Cycles')
                    #     plt.legend()
                    #     plt.grid(True)
                    #     plt.savefig('IC_vs_Voltage_for_selected_cycles.png', dpi=300)
                    # CC是恒流充电阶段 or CV是恒压充电阶段
                    df_cc = df_lim[df_lim['Step_Index'] == 2]
                    df_cc['IC'] = (
                            (df_cc['Charge_Capacity(Ah)'].shift(-1) - df_cc['Charge_Capacity(Ah)']) /
                            (df_cc['Voltage(V)'].shift(-1) - df_cc['Voltage(V)']))
                    df_cc = df_cc[(df_cc['IC'] > 0) & (df_cc['IC'] <= 5)]
                    # 1. 按 Voltage(V) 排序
                    df_sorted = df_cc.sort_values(by='Voltage(V)').reset_index(drop=True)
                    df_sorted['IC_smooth'] = (df_sorted['IC'].rolling(window=16, center=True).mean())
                    # 2. 找波峰和波谷
                    peaks, _ = find_peaks(
                        df_sorted['IC_smooth'],
                        distance=5,  # 最小距离为 10 个数据点
                        prominence=0.2,  # 波峰显著性至少为 0.2
                        height=1.0  # 波峰高度至少为 0.0
                    )  # 波峰
                    # 3. 提取波峰和波谷坐标
                    peaks_df = df_sorted.iloc[peaks]

                    df_cv = df_lim[df_lim['Step_Index'] == 4]
                    CCCT.append(np.max(df_cc['Test_Time(s)']) - np.min(df_cc['Test_Time(s)']))
                    CVCT.append(np.max(df_cv['Test_Time(s)']) - np.min(df_cv['Test_Time(s)']))

                    # Discharging
                    df_d = df_lim[df_lim['Step_Index'] == 7]
                    d_v = df_d['Voltage(V)']
                    d_c = df_d['Current(A)']
                    d_t = df_d['Test_Time(s)']
                    d_im = df_d['Internal_Resistance(Ohm)']
                    df_d['IC'] = (
                                         (df_d['Discharge_Capacity(Ah)'].shift(-1) - df_d['Discharge_Capacity(Ah)']) /
                                         (df_d['Voltage(V)'].shift(-1) - df_d['Voltage(V)'])) * -1
                    # 1. 按 Voltage(V) 排序
                    df_sorted_d = df_d.sort_values(by='Voltage(V)').reset_index(drop=True)
                    df_sorted_d['IC_smooth'] = (df_sorted_d['IC'].rolling(window=16, center=True).mean())
                    # 2. 找波峰和波谷
                    peaks, _ = find_peaks(
                        df_sorted_d['IC_smooth'],
                        distance=5,  # 最小距离为 10 个数据点
                        prominence=0.2,  # 波峰显著性至少为 0.2
                        height=1.0  # 波峰高度至少为 0.0
                    )  # 波峰
                    # 3. 提取波峰和波谷坐标
                    peaks_df_d = df_sorted_d.iloc[peaks]
                    # 用于将不同循环次数的各个参数数据保存起来
                    if c == 10:
                        # c_v = df_cc['Voltage(V)']
                        # c_v.to_csv(name+'_charging_voltage.csv', index=False)
                        # d_v.to_csv(name+'_voltage.csv', index=False)

                        time_diff = np.diff(list(d_t))
                        d_c_tmp = np.array(list(d_c))[1:]
                        discharge_capacity = time_diff * d_c_tmp / 3600  # Q = A*h
                        discharge_capacity = [np.sum(discharge_capacity[:n]) for n in
                                              range(discharge_capacity.shape[0])]
                        d_ca_v = pd.DataFrame()
                        # d_ca_v['Voltage(V)'] = d_v.reset_index(drop=True)
                        d_ca_v['C_Voltage(V)'] = df_sorted['Voltage(V)']
                        # d_ca_v['discharge_capacity'] = pd.Series(discharge_capacity)
                        d_ca_v['D_Voltage(V)'] = df_sorted_d['Voltage(V)']
                        d_ca_v['IC_c'] = df_sorted['IC_smooth']
                        d_ca_v['IC_d'] = df_sorted_d['IC_smooth']
                        d_ca_v.to_csv(name + '_discharging_capacity_voltage.csv', index=False)
                    elif c == 200 or c == 400 or c == 600 or c == 800:
                        d_ca_v = pd.read_csv(name + '_discharging_capacity_voltage.csv')
                        time_diff = np.diff(list(d_t))
                        d_c_tmp = np.array(list(d_c))[1:]
                        discharge_capacity = time_diff * d_c_tmp / 3600  # Q = A*h
                        discharge_capacity = [np.sum(discharge_capacity[:n]) for n in
                                              range(discharge_capacity.shape[0])]
                        new_col = 'Cycle_' + str(c) + 'cv'
                        new_col2 = 'Cycle_' + str(c) + 'dv'
                        new_col3 = 'Cycle_' + str(c) + 'ic_c'
                        new_col4 = 'Cycle_' + str(c) + 'ic_d'
                        # d_ca_v[new_col] = d_v.reset_index(drop=True)
                        d_ca_v[new_col] = df_sorted['Voltage(V)']
                        # d_ca_v[new_col2] = pd.Series(discharge_capacity)
                        d_ca_v[new_col2] = df_sorted_d['Voltage(V)']
                        d_ca_v[new_col3] = df_sorted['IC_smooth']
                        d_ca_v[new_col4] = df_sorted_d['IC_smooth']
                        d_ca_v.to_csv(name + '_discharging_capacity_voltage.csv', index=False)

                        # c_v = df_cc['Voltage(V)']
                        # # 读取CSV文件
                        # df_charging_voltage = pd.read_csv(name + '_charging_voltage.csv')
                        # # 将这一列添加到读取的数据中
                        # new_col = 'Cycle_' + str(c)
                        # df_charging_voltage[new_col] = c_v.reset_index(drop=True)
                        # # 将结果保存回CSV文件
                        # df_charging_voltage.to_csv(name + '_charging_voltage.csv', index=False)
                        #
                        # # 读取CSV文件
                        # df_voltage = pd.read_csv(name+'_voltage.csv')
                        # # 将这一列添加到读取的数据中
                        # new_col = 'Cycle_'+str(c)
                        # df_voltage[new_col] = d_v.reset_index(drop=True)
                        # # 将结果保存回CSV文件
                        # df_voltage.to_csv(name+'_voltage.csv', index=False)
                    #     # 绘制 IC 与电压的关系
                    #     plt.plot(df_sorted_d['Voltage(V)'], df_sorted_d['IC_smooth'], label=f'Cycle {c}')
                    #     plt.xlabel('Voltage (V)')
                    #     plt.ylabel('IC (dQ/dV)')
                    #     plt.title('IC vs Voltage for different Cycles')
                    #     # 添加图例
                    #     plt.legend()
                    #     # 显示网格
                    #     plt.grid(True)
                    #     # 保存图像到文件
                    #     plt.savefig('IC_vs_Voltage_for_selected_cycles.png', dpi=300)

                    if (len(list(d_c)) != 0) & (peaks_df.shape[0] != 0) & (peaks_df_d.shape[0] != 0):
                        time_diff = np.diff(list(d_t))
                        d_c = np.array(list(d_c))[1:]
                        discharge_capacity = time_diff * d_c / 3600  # Q = A*h
                        discharge_capacity = [np.sum(discharge_capacity[:n]) for n in
                                              range(discharge_capacity.shape[0])]
                        discharge_capacities.append(-1 * discharge_capacity[-1])

                        dec = np.abs(np.array(d_v) - 3.8)[1:]
                        start = np.array(discharge_capacity)[np.argmin(dec)]
                        dec = np.abs(np.array(d_v) - 3.4)[1:]
                        end = np.array(discharge_capacity)[np.argmin(dec)]
                        health_indicator.append(-1 * (end - start))

                        peaks_last = peaks_df['Voltage(V)'].iloc[-1]
                        indirect_peak_Vol.append(peaks_df['Voltage(V)'].iloc[-1])
                        # 创建插值函数
                        interpolate_func = interp1d(
                            df_sorted['Voltage(V)'],
                            df_sorted['IC_smooth'],
                            kind='linear',  # 插值类型，可选 'linear', 'quadratic', 'cubic'
                            fill_value="extrapolate"  # 允许外插（如果输入值超出范围）
                        )
                        indirect_peak_before_IC.append(
                            peaks_df_d['IC_smooth'].iloc[-1] - interpolate_func(peaks_last - 0.05))
                        indirect_peak_after_IC.append(
                            peaks_df_d['IC_smooth'].iloc[-1] - interpolate_func(peaks_last + 0.05))
                        indirect_peak_IC.append(peaks_df['IC_smooth'].iloc[-1])
                        indirect_d_peak_Vol.append(peaks_df_d['Voltage(V)'].iloc[-1])
                        indirect_d_peak_IC.append(peaks_df_d['IC_smooth'].iloc[-1])
                        c_voltage_mean.append(df_cc['Voltage(V)'].mean())
                        c_voltage_std.append(df_cc['Voltage(V)'].var())
                        c_current_mean.append(df_cv['Current(A)'].mean())
                        c_current_std.append(df_cv['Current(A)'].var())
                        d_voltage_mean.append(d_v.mean())
                        d_voltage_std.append(d_v.var())

                        internal_resistance.append(np.mean(np.array(d_im)))
                        count += 1

                discharge_capacities = np.array(discharge_capacities)
                health_indicator = np.array(health_indicator)
                indirect_peak_Vol = np.array(indirect_peak_Vol)
                indirect_peak_before_IC = np.array(indirect_peak_before_IC)
                indirect_peak_after_IC = np.array(indirect_peak_after_IC)
                indirect_peak_IC = np.array(indirect_peak_IC)
                indirect_d_peak_Vol = np.array(indirect_d_peak_Vol)
                indirect_d_peak_IC = np.array(indirect_d_peak_IC)
                c_voltage_mean = np.array(c_voltage_mean)
                c_voltage_std = np.array(c_voltage_std)
                c_current_mean = np.array(c_current_mean)
                c_current_std = np.array(c_current_std)
                d_voltage_mean = np.array(d_voltage_mean)
                d_voltage_std = np.array(d_voltage_std)
                internal_resistance = np.array(internal_resistance)
                CCCT = np.array(CCCT)
                CVCT = np.array(CVCT)

                idx = self.drop_outlier(discharge_capacities, count, 40)
                # 找到最接近80%容量的cycle
                EOL = discharge_capacities[idx[1]] * 0.8
                EOL_cycle = np.argmin(np.abs(discharge_capacities - EOL))
                RUL = np.linspace(EOL_cycle, EOL_cycle - count + 1, count)

                df_result = pd.DataFrame({'cycle': np.linspace(1, idx.shape[0], idx.shape[0]),
                                          'capacity': discharge_capacities[idx],
                                          'SoH': health_indicator[idx],
                                          'RUL': RUL[idx],
                                          'indirect_peak_Vol': indirect_peak_Vol[idx],
                                          'indirect_peak_IC': indirect_peak_IC[idx],
                                          'indirect_peak_before_IC': indirect_peak_before_IC[idx],
                                          'indirect_peak_after_IC': indirect_peak_after_IC[idx],
                                          'indirect_d_peak_Vol': indirect_d_peak_Vol[idx],
                                          'indirect_d_peak_IC': indirect_d_peak_IC[idx],
                                          'c_voltage_mean': c_voltage_mean[idx],
                                          'c_voltage_std': c_voltage_std[idx],
                                          'c_current_mean': c_current_mean[idx],
                                          'c_current_std': c_current_std[idx],
                                          'd_voltage_mean': d_voltage_mean[idx],
                                          'd_voltage_std': d_voltage_std[idx],
                                          'resistance': internal_resistance[idx],
                                          'CCCT': CCCT[idx],
                                          'CVCT': CVCT[idx]})
                # df_result = pd.DataFrame({'RUL': RUL[idx],
                #                           'indirect_peak_Vol': indirect_peak_Vol[idx],
                #                           'indirect_peak_IC': indirect_peak_IC[idx],
                #                           'indirect_peak_before_IC': indirect_peak_before_IC[idx],
                #                           'indirect_peak_after_IC': indirect_peak_after_IC[idx],
                #                           'indirect_d_peak_Vol': indirect_d_peak_Vol[idx],
                #                           'indirect_d_peak_IC': indirect_d_peak_IC[idx]})
                correlation_matrix = df_result.corr()
                spearman_matrix = df_result.corr(method='spearman')
                # 计算斯皮尔曼p值矩阵
                _, p_value_matrix = spearmanr(df_result)
                p_value_df = pd.DataFrame(p_value_matrix, columns=df_result.columns, index=df_result.columns)

                # 保存为 Excel 文件
                output_file = preloader_path + name + 'correlation_matrix.xlsx'
                correlation_matrix.to_excel(output_file, sheet_name='Correlation Matrix')
                spearman_matrix.to_excel(output_file, sheet_name='Spearman Matrix')
                p_value_df.to_excel(output_file, sheet_name='P Value Matrix')
                # 保存到同一个 Excel 文件中的不同 sheet
                with pd.ExcelWriter(output_file, engine='xlsxwriter') as writer:
                    correlation_matrix.to_excel(writer, sheet_name='Correlation Matrix')
                    spearman_matrix.to_excel(writer, sheet_name='Spearman Matrix')
                    p_value_df.to_excel(writer, sheet_name='P Value Matrix')
                print(f"相关性矩阵已保存为 {output_file}")

                Battery[name] = df_result
            with open(preloader_path + datas_path, 'wb') as f:
                pickle.dump(Battery, f)
        return Battery

    def build_sequences(self, text, window_size, label_len, pre_len):
        x, y = [], []
        cycle_x, cycle_y = [], []
        text = text.values
        for i in range(len(text) - window_size - pre_len):
            sequence = text[i:i + window_size]
            sequence_cycle = np.linspace(i + 1, i + window_size, window_size)
            target = text[i + pre_len:i + window_size + pre_len]
            target_cycle = np.linspace(i + pre_len + 1, i + window_size + pre_len, window_size)

            x.append(sequence)
            y.append(target)
            cycle_x.append(sequence_cycle)
            cycle_y.append(target_cycle)
        return np.array(x), np.array(y), np.array(cycle_x), np.array(cycle_y)

    @staticmethod
    def indirect_sequences(inputs, output, seq_len, label_len, pre_len):
        # 归一化
        # mean = np.mean(inputs, axis=0)
        # std = np.std(inputs, axis=0)
        # inputs = (inputs - mean) / std
        # text:list of capacity
        x, y = [], []
        cycle_x, cycle_y = [], []
        # x_enc = inputs.permute(1, 0).contiguous()
        for i in range(len(inputs) - seq_len - pre_len):
            sequence = inputs[i:i + seq_len]
            sequence_cycle = np.linspace(i + 1, i + seq_len, seq_len)
            target = output[i + seq_len - label_len: i + seq_len + pre_len]
            target_cycle = np.linspace(i + seq_len - label_len + 1, i + seq_len + pre_len, pre_len + label_len)

            x.append(sequence)
            y.append(target)
            cycle_x.append(sequence_cycle)
            cycle_y.append(target_cycle)
        return np.array(x), np.array(y), np.array(cycle_x), np.array(cycle_y)

    @staticmethod
    def KAN_sequences(inputs, outputs):
        cycle = np.linspace(1, len(inputs))
        return torch.from_numpy(np.array(inputs)), torch.from_numpy(np.array(outputs)), torch.from_numpy(
            np.array(cycle))

    def get_train_test(self, data_dict, train_name, test_name, seq_len, label_len, pre_len):
        # data_sequence = data_dict[name]['capacity']
        # train_data, test_data = data_sequence[:window_size + 1], data_sequence[window_size + 1:]
        # train_x, train_y = self.build_sequences(text=train_data, window_size=window_size)
        for k, v in data_dict.items():
            if k == train_name:
                # start_point = int(len(v['capacity'] - seq_len - pre_len + 1) * 0.5)
                # data_x, data_y, cycle_x, cycle_y = self.build_sequences(text=v['capacity'], window_size=16)
                # data_x, data_y, cycle_x, cycle_y = self.indirect_sequences(v[['c_voltage_mean', 'c_voltage_std',
                #                                                               'd_voltage_mean', 'd_voltage_std']],
                #                                                            v[['indirect_d_peak_IC', 'SoH', 'capacity']],
                #                                                            seq_len, label_len, pre_len)
                data_x, data_y, cycle_x = self.KAN_sequences(v[['c_voltage_mean', 'c_voltage_std',
                                                                'd_voltage_mean', 'd_voltage_std']],
                                                             v[['indirect_peak_IC', 'SoH', 'indirect_d_peak_IC']])
                cycle_y = cycle_x
                # start_point = int(len(data_y) * 0.5)

                # train_x, train_y, train_cycle_x, train_cycle_y = (data_x[:start_point], data_y[:start_point],
                #                                                   cycle_x[:start_point], cycle_y[:start_point])
                train_x, train_y, train_cycle_x, train_cycle_y = (data_x, data_y, cycle_x, cycle_y)

                # pre_index = [i + start_point + seq_len for i in range(int(len(test_y) / 24) * 24)]
                # pre_index = [i + start_point + seq_len for i in range(len(test_y))]
                # pre_index = [i + start_point + window_size for i in range(len(test_y))]
            if k == test_name:
                test_x, test_y, test_cycle_x = self.KAN_sequences(v[['c_voltage_mean', 'c_voltage_std',
                                                                     'd_voltage_mean', 'd_voltage_std']],
                                                                  v[['indirect_peak_IC', 'SoH', 'indirect_d_peak_IC']])
                test_cycle_y = test_cycle_x

                pre_index = [i + seq_len for i in range(int(len(test_y) / 24) * 24)]
                # pre_index = [i + start_point + seq_len for i in range(len(test_y))]
                # pre_index = [i + start_point + window_size for i in range(len(test_y))]
        return train_x, train_y, test_x, test_y, pre_index, train_cycle_x, train_cycle_y, test_cycle_x, test_cycle_y
        # if k != name:
        #     data_x, data_y = self.build_sequences(text=v['capacity'], window_size=window_size)
        #     train_x, train_y = np.r_[train_x, data_x], np.r_[train_y, data_y]

        # return train_x, train_y, list(train_data), list(test_data)

    def rul_train_test(self, data_dict, train_name, test_name, seq_len, label_len, pre_len):
        # data_sequence = data_dict[name]['capacity']
        # train_data, test_data = data_sequence[:window_size + 1], data_sequence[window_size + 1:]
        # train_x, train_y = self.build_sequences(text=train_data, window_size=window_size)
        for k, v in data_dict.items():
            if k == train_name:
                # start_point = int(len(v['capacity'] - seq_len - pre_len + 1) * 0.5)
                # data_x, data_y, cycle_x, cycle_y = self.build_sequences(text=v['capacity'], window_size=16)
                # data_x, data_y, cycle_x, cycle_y = self.indirect_sequences(v[['c_voltage_mean', 'c_voltage_std',
                #                                                               'd_voltage_mean', 'd_voltage_std']],
                #                                                            v[['indirect_d_peak_IC', 'SoH', 'capacity']],
                #                                                            seq_len, label_len, pre_len)
                data_x, data_y, cycle_x = self.KAN_sequences(v[['c_voltage_mean', 'c_voltage_std',
                                                                'd_voltage_mean', 'd_voltage_std',
                                                                'indirect_peak_IC', 'SoH', 'indirect_d_peak_IC']],
                                                             v[['capacity']])
                cycle_y = cycle_x
                # start_point = int(len(data_y) * 0.5)

                # train_x, train_y, train_cycle_x, train_cycle_y = (data_x[:start_point], data_y[:start_point],
                #                                                   cycle_x[:start_point], cycle_y[:start_point])
                train_x, train_y, train_cycle_x, train_cycle_y = (data_x, data_y, cycle_x, cycle_y)

                # pre_index = [i + start_point + seq_len for i in range(int(len(test_y) / 24) * 24)]
                # pre_index = [i + start_point + seq_len for i in range(len(test_y))]
                # pre_index = [i + start_point + window_size for i in range(len(test_y))]
            elif k == test_name:
                test_x, test_y, cycle_x = self.KAN_sequences(v[['c_voltage_mean', 'c_voltage_std',
                                                                'd_voltage_mean', 'd_voltage_std',
                                                                'indirect_peak_IC', 'SoH', 'indirect_d_peak_IC']],
                                                             v[['capacity']])
                test_cycle_x = cycle_x
                test_cycle_y = cycle_x

                pre_index = [i + seq_len for i in range(int(len(test_y) / 24) * 24)]
                # pre_index = [i + start_point + seq_len for i in range(len(test_y))]
                # pre_index = [i + start_point + window_size for i in range(len(test_y))]
        return train_x, train_y, test_x, test_y, pre_index, train_cycle_x, train_cycle_y, test_cycle_x, test_cycle_y
        # if k != name:
        #     data_x, data_y = self.build_sequences(text=v['capacity'], window_size=window_size)
        #     train_x, train_y = np.r_[train_x, data_x], np.r_[train_y, data_y]

        # return train_x, train_y, list(train_data), list(test_data)

    def llm_train_test(self, data_dict, name, seq_len, label_len, pre_len):
        for k, v in data_dict.items():
            if k == name:
                data_x, data_y, cycle_x, cycle_y = self.build_sequences(text=v[['c_voltage_mean', 'c_voltage_std',
                                                                                'd_voltage_mean', 'd_voltage_std']],
                                                                        # 'indirect_peak_IC', 'SoH',
                                                                        # 'indirect_d_peak_IC']],
                                                                        window_size=seq_len, label_len=label_len,
                                                                        pre_len=pre_len)
                start_point = int(len(data_y) * 0.5)

                train_x, train_y, train_cycle_x, train_cycle_y = (data_x[:start_point], data_y[:start_point],
                                                                  cycle_x[:start_point], cycle_y[:start_point])
                test_x, test_y, test_cycle_x, test_cycle_y = (data_x[start_point:], data_y[start_point:],
                                                              cycle_x[start_point:], cycle_y[start_point:])

                pre_index = [i + start_point + seq_len for i in range(int(len(test_y) / 6) * 6)]
                return train_x, train_y, test_x, test_y, pre_index, train_cycle_x, train_cycle_y, test_cycle_x, test_cycle_y

    def get_kan_llm_test(self, data_dict, name, seq_len, label_len, pre_len):
        # data_sequence = data_dict[name]['capacity']
        # train_data, test_data = data_sequence[:window_size + 1], data_sequence[window_size + 1:]
        # train_x, train_y = self.build_sequences(text=train_data, window_size=window_size)
        for k, v in data_dict.items():
            if k == name:
                data_x, data_y, data_cycle_x, data_cycle_y = self.indirect_sequences(
                    v[['c_voltage_mean', 'c_voltage_std', 'd_voltage_mean', 'd_voltage_std']],
                    v[['capacity']],
                    seq_len, label_len, pre_len)

                start_point = int(len(data_x) * 0.5)

                pre_index = [i + seq_len for i in range(len(data_x) + seq_len)]
                # pre_index = [i + start_point + seq_len for i in range(len(test_y))]
                # pre_index = [i + start_point + window_size for i in range(len(test_y))]
        return (torch.from_numpy(data_x[:start_point]), torch.from_numpy(data_y[:start_point]),
                torch.from_numpy(data_cycle_x[:start_point]), torch.from_numpy(data_cycle_y[:start_point]),
                torch.from_numpy(data_x[start_point:][::pre_len]), torch.from_numpy(data_y[start_point:][::pre_len]),
                pre_index[start_point:],
                torch.from_numpy(data_cycle_x[start_point:][::pre_len]),
                torch.from_numpy(data_cycle_y[start_point:][::pre_len]))
        # if k != name:
        #     data_x, data_y = self.build_sequences(text=v['capacity'], window_size=window_size)
        #     train_x, train_y = np.r_[train_x, data_x], np.r_[train_y, data_y]

        # return train_x, train_y, list(train_data), list(test_data)


def compute_ic(voltage, current, time):
    """
    计算 IC 曲线（差分法更稳健）:
    - 先用梯形法累积电荷量到 Ah: dQ_Ah = 0.5*(I[k]+I[k+1]) * (t[k+1]-t[k]) / 3600
    - 再对 Q 与 V 做“逐段”导数: IC ≈ dQ/dV（对应每段的中点电压）
    返回: V_mid(每段中点电压), IC(Ah/V)
    """
    v = np.asarray(voltage, dtype=float)
    i = np.asarray(current, dtype=float)
    t = np.asarray(time, dtype=float)

    # 保证按时间排序，去掉 NaN/Inf
    mask = np.isfinite(v) & np.isfinite(i) & np.isfinite(t)
    v, i, t = v[mask], i[mask], t[mask]
    if v.size < 2:
        return np.array([]), np.array([])

    idx = np.argsort(t)
    t, v, i = t[idx], v[idx], i[idx]

    dt = np.diff(t)  # secs
    if np.any(dt <= 0):
        # 若时间有不严格递增的异常点，做一次去除
        keep = dt > 0
        # 对齐到长度 N-1 的量，之后再回构
        t = t[np.r_[True, keep]]
        v = v[np.r_[True, keep]]
        i = i[np.r_[True, keep]]
        dt = np.diff(t)
        if dt.size == 0:
            return np.array([]), np.array([])

    # 梯形法得到每段的 dQ (Ah)
    dQ_Ah = 0.5 * (i[:-1] + i[1:]) * dt / 3600.0
    dV = np.diff(v)
    V_mid = 0.5 * (v[:-1] + v[1:])

    seg_mask = np.isfinite(dQ_Ah) & np.isfinite(dV) & (np.abs(dV) > EPS)
    if not np.any(seg_mask):
        return np.array([]), np.array([])

    IC = dQ_Ah[seg_mask] / dV[seg_mask]  # Ah/V
    V_mid = V_mid[seg_mask]
    # 转成 DataFrame
    df_ic = pd.DataFrame({
        "Voltage(V)": V_mid,
        "IC": IC
    })
    # 1. 过滤 IC 范围
    df_cc = df_ic[(df_ic['IC'] > 0) & (df_ic['IC'] <= 5)].copy()

    # 2. 按电压排序
    df_sorted = df_cc.sort_values(by='Voltage(V)').reset_index(drop=True)

    # 3. 平滑处理
    df_sorted['IC_smooth'] = df_sorted['IC'].rolling(window=16, center=True).mean()

    # 4. 找波峰
    peaks, _ = find_peaks(
        df_sorted['IC_smooth'],
        distance=5,
        prominence=0.3,
        height=2.0
    )

    # 5. 提取波峰
    peaks_df = df_sorted.iloc[peaks]

    # 只保留最大值的波峰
    if not peaks_df.empty:
        main_peak = peaks_df.loc[peaks_df['Voltage(V)'].idxmax()]
        # print("主波峰：", main_peak)
    else:
        print("未找到主波峰")


    return df_sorted, main_peak


def compute_discharge_capacity(voltage, current, time, v_high=3.8, v_low=3.4):
    """
    计算放电过程中电压从 v_high 降到 v_low 的放电电荷量 (Ah)。
    通过 Q(t) 插值到 V=3.8 和 V=3.4 时刻，求两者之差的绝对值。
    前提：voltage 在该段基本单调下降（我们在过滤中已截到最小值点）。
    """
    v = np.asarray(voltage, float)
    i = np.asarray(current, float)
    t = np.asarray(time, float)

    mask = np.isfinite(v) & np.isfinite(i) & np.isfinite(t)
    v, i, t = v[mask], i[mask], t[mask]
    if v.size < 2:
        return None

    # 按时间排序
    idx = np.argsort(t)
    t, v, i = t[idx], v[idx], i[idx]

    # 确保电压覆盖 3.8→3.4 区间
    if np.nanmax(v) < v_high or np.nanmin(v) > v_low:
        return None

    # 累积 Q(t) (Ah) —— 梯形积分
    dQ_Ah = 0.5 * (i[:-1] + i[1:]) * np.diff(t) / 3600.0
    Q_Ah = np.concatenate([[0.0], np.cumsum(dQ_Ah)])

    # 为了用 np.interp，需要自变量单调增；这里对 v 做“增序”插值到 t
    # 放电段 v 通常下降，所以反转后 v_rev 增加
    v_rev, t_rev = v[::-1], t[::-1]
    t_at_38 = np.interp(v_high, v_rev, t_rev)
    t_at_34 = np.interp(v_low, v_rev, t_rev)

    # 在 Q(t) 上取对应时刻的容量
    q_38 = np.interp(t_at_38, t, Q_Ah)
    q_34 = np.interp(t_at_34, t, Q_Ah)

    return abs(q_34 - q_38)  # Ah（正值）


def filter_charge(voltage, current, time):
    """过滤充电数据：去掉前三个点，电压<4.2"""
    voltage = voltage[3:]
    current = current[3:]
    time = time[3:]
    mask = current > 1.48
    return voltage[mask], current[mask], time[mask]


def filter_discharge(voltage, current, time):
    """过滤放电数据：去掉前三个点，只保留下降部分"""
    voltage = voltage[3:]
    current = current[3:]
    time = time[3:]
    # 找到最小值的位置
    min_idx = np.argmin(voltage)
    voltage = voltage[:min_idx + 1]
    current = current[:min_idx + 1]
    time = time[:min_idx + 1]
    return voltage, current, time


class NASAData():
    def __init__(self, base_path="./"):
        self.pre_index = None
        self.path = base_path + DATA_PATH
        self.logger = logging.getLogger()

    def drop_outlier(self, array, count, bins):
        index = []
        range_ = np.arange(1, count, bins)
        for i in range_[:-1]:
            array_lim = array[i:i + bins]
            sigma = np.std(array_lim)
            mean = np.mean(array_lim)
            th_max, th_min = mean + sigma * 2, mean - sigma * 2
            idx = np.where((array_lim < th_max) & (array_lim > th_min))
            idx = idx[0] + i
            index.extend(list(idx))
        return np.array(index)

    def get_data_all(self, names):
        Battery = {}
        datas_path = 'dates_nasa.pkl'
        # datas_path = 'dates.pkl'
        preloader_path = DATA_PATH + "/preloader/"
        test = False
        if os.path.exists(preloader_path + datas_path):
            with open(preloader_path + datas_path, 'rb') as f:
                Battery = pickle.load(f)
            if test:
                for name in names:
                    df_result = Battery[name]
                    # 最小二乘回归
                    # 提取特征和多个目标变量
                    X = df_result[['c_voltage_mean', 'c_voltage_std', 'd_voltage_mean', 'd_voltage_std']]  # 特征
                    y = df_result[['indirect_peak_IC', 'SoH', 'indirect_d_peak_IC']]  # 目标（多个）

                    # 扩展特征，使用二次多项式特征
                    poly = PolynomialFeatures(degree=2)
                    X_poly = poly.fit_transform(X)

                    # 创建线性回归模型
                    model = LinearRegression()

                    # 使用 MultiOutputRegressor 来处理多个目标回归
                    multi_output_model = MultiOutputRegressor(model)

                    # 拟合模型
                    multi_output_model.fit(X_poly, y)

                    # 获取回归系数和截距（对于线性回归，截距和回归系数是可以获取的）
                    print("回归系数 (y1, y2):", multi_output_model.estimators_[0].coef_,
                          multi_output_model.estimators_[1].coef_,
                          multi_output_model.estimators_[2].coef_)
                    print("截距 (y1, y2):", multi_output_model.estimators_[0].intercept_,
                          multi_output_model.estimators_[1].intercept_,
                          multi_output_model.estimators_[2].intercept_)

                    # 使用模型进行预测
                    y_pred = multi_output_model.predict(X_poly)

                    # 保存结果
                    # 使用np.savetxt保存为CSV文件
                    np.savetxt(preloader_path + name + 'PolynomialFeatures.csv', np.column_stack((y.values, y_pred)),
                               delimiter=',',
                               header='indirect_peak_IC,SoH,indirect_d_peak_IC,indirect_peak_IC_pred,SoH_pred,indirect_d_peak_IC_pred',
                               comments='')
        else:
            for name in names:
                # if name in ['CS2_36', 'CS2_37', 'CS2_38']:
                #     print(name + ' is pass!')
                #     continue
                if name == 'CS2_35':
                    file = 'B0005'
                elif name == 'CS2_36':
                    file = 'B0006'
                elif name == 'CS2_37':
                    file = 'B0007'
                elif name == 'CS2_38':
                    file = 'B0018'
                print('Load Dataset ' + file + ' ...')
                path = DATA_PATH + file + '.mat'
                mat = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
                cycles = mat[file]
                cycles = cycles.cycle

                c_voltage_mean = []
                c_voltage_std = []
                indirect_peak_Vol = []
                indirect_peak_IC = []
                d_voltage_mean = []
                d_voltage_std = []
                indirect_d_peak_Vol = []
                indirect_d_peak_IC = []
                discharge_capacities = []
                caps = []
                for c in cycles:
                    if c.type == 'charge':
                        v = np.array(c.data.Voltage_measured).flatten()
                        i = np.array(c.data.Current_measured).flatten()
                        t = np.array(c.data.Time).flatten()
                        v, i, t = filter_charge(v, i, t)
                        if len(v) <= 50:
                            continue
                        _, ic_df = compute_ic(v, i, t)
                        try:
                            c_voltage_mean.append(np.mean(v))
                            c_voltage_std.append(np.var(v))
                            indirect_peak_Vol.append(ic_df['Voltage(V)'])
                            indirect_peak_IC.append(ic_df['IC_smooth'])
                        except ValueError as e:
                            print(f"错误: {e}")
                            print('充电过程的数据长度：', len(v))

                    elif c.type == 'discharge':
                        v = np.array(c.data.Voltage_measured).flatten()
                        i = np.array(c.data.Current_measured).flatten()
                        t = np.array(c.data.Time).flatten()
                        v, i, t = filter_discharge(v, i, t)
                        if len(v) <= 50:
                            continue
                        _, ic_df = compute_ic(v, i, t)
                        cap = compute_discharge_capacity(v, i, t)
                        d_voltage_mean.append(np.mean(v))
                        d_voltage_std.append(np.var(v))
                        indirect_d_peak_Vol.append(ic_df['Voltage(V)'])
                        indirect_d_peak_IC.append(ic_df['IC_smooth'])
                        discharge_capacities.append(c.data.Capacity)
                        caps.append(cap)

                try:
                    df_result = pd.DataFrame({'cycle': np.linspace(1, len(discharge_capacities), len(discharge_capacities)),
                                              'capacity': discharge_capacities,
                                              'SoH': caps,
                                              'indirect_peak_Vol': indirect_peak_Vol,
                                              'indirect_peak_IC': indirect_peak_IC,
                                              'indirect_d_peak_Vol': indirect_d_peak_Vol,
                                              'indirect_d_peak_IC': indirect_d_peak_IC,
                                              'c_voltage_mean': c_voltage_mean,
                                              'c_voltage_std': c_voltage_std,
                                              'd_voltage_mean': d_voltage_mean,
                                              'd_voltage_std': d_voltage_std})
                except ValueError as e:
                    print(f"错误: {e}")
                    print('充电过程的数据长度：', len(c_voltage_mean))
                    print('放电过程的数据长度：', len(d_voltage_mean))
                Battery[name] = df_result
            with open(preloader_path + datas_path, 'wb') as f:
                pickle.dump(Battery, f)
        return Battery

    def build_sequences(self, text, window_size, label_len, pre_len):
        x, y = [], []
        cycle_x, cycle_y = [], []
        text = text.values
        for i in range(len(text) - window_size - pre_len):
            sequence = text[i:i + window_size]
            sequence_cycle = np.linspace(i + 1, i + window_size, window_size)
            target = text[i + pre_len:i + window_size + pre_len]
            target_cycle = np.linspace(i + pre_len + 1, i + window_size + pre_len, window_size)

            x.append(sequence)
            y.append(target)
            cycle_x.append(sequence_cycle)
            cycle_y.append(target_cycle)
        return np.array(x), np.array(y), np.array(cycle_x), np.array(cycle_y)

    @staticmethod
    def indirect_sequences(inputs, output, seq_len, label_len, pre_len):
        # 归一化
        # mean = np.mean(inputs, axis=0)
        # std = np.std(inputs, axis=0)
        # inputs = (inputs - mean) / std
        # text:list of capacity
        x, y = [], []
        cycle_x, cycle_y = [], []
        # x_enc = inputs.permute(1, 0).contiguous()
        for i in range(len(inputs) - seq_len - pre_len):
            sequence = inputs[i:i + seq_len]
            sequence_cycle = np.linspace(i + 1, i + seq_len, seq_len)
            target = output[i + seq_len - label_len: i + seq_len + pre_len]
            target_cycle = np.linspace(i + seq_len - label_len + 1, i + seq_len + pre_len, pre_len + label_len)

            x.append(sequence)
            y.append(target)
            cycle_x.append(sequence_cycle)
            cycle_y.append(target_cycle)
        return np.array(x), np.array(y), np.array(cycle_x), np.array(cycle_y)

    @staticmethod
    def KAN_sequences(inputs, outputs):
        cycle = np.linspace(1, len(inputs))
        return torch.from_numpy(np.array(inputs)), torch.from_numpy(np.array(outputs)), torch.from_numpy(
            np.array(cycle))

    def get_train_test(self, data_dict, train_name, test_name, seq_len, label_len, pre_len):
        # data_sequence = data_dict[name]['capacity']
        # train_data, test_data = data_sequence[:window_size + 1], data_sequence[window_size + 1:]
        # train_x, train_y = self.build_sequences(text=train_data, window_size=window_size)
        for k, v in data_dict.items():
            if k == train_name:
                # start_point = int(len(v['capacity'] - seq_len - pre_len + 1) * 0.5)
                # data_x, data_y, cycle_x, cycle_y = self.build_sequences(text=v['capacity'], window_size=16)
                # data_x, data_y, cycle_x, cycle_y = self.indirect_sequences(v[['c_voltage_mean', 'c_voltage_std',
                #                                                               'd_voltage_mean', 'd_voltage_std']],
                #                                                            v[['indirect_d_peak_IC', 'SoH', 'capacity']],
                #                                                            seq_len, label_len, pre_len)
                data_x, data_y, cycle_x = self.KAN_sequences(v[['c_voltage_mean', 'c_voltage_std',
                                                                'd_voltage_mean', 'd_voltage_std']],
                                                             v[['indirect_peak_IC', 'SoH', 'indirect_d_peak_IC']])
                cycle_y = cycle_x
                # start_point = int(len(data_y) * 0.5)

                # train_x, train_y, train_cycle_x, train_cycle_y = (data_x[:start_point], data_y[:start_point],
                #                                                   cycle_x[:start_point], cycle_y[:start_point])
                train_x, train_y, train_cycle_x, train_cycle_y = (data_x, data_y, cycle_x, cycle_y)

                # pre_index = [i + start_point + seq_len for i in range(int(len(test_y) / 24) * 24)]
                # pre_index = [i + start_point + seq_len for i in range(len(test_y))]
                # pre_index = [i + start_point + window_size for i in range(len(test_y))]
            if k == test_name:
                test_x, test_y, test_cycle_x = self.KAN_sequences(v[['c_voltage_mean', 'c_voltage_std',
                                                                     'd_voltage_mean', 'd_voltage_std']],
                                                                  v[['indirect_peak_IC', 'SoH', 'indirect_d_peak_IC']])
                test_cycle_y = test_cycle_x

                pre_index = [i + seq_len for i in range(int(len(test_y) / 24) * 24)]
                # pre_index = [i + start_point + seq_len for i in range(len(test_y))]
                # pre_index = [i + start_point + window_size for i in range(len(test_y))]
        return train_x, train_y, test_x, test_y, pre_index, train_cycle_x, train_cycle_y, test_cycle_x, test_cycle_y
        # if k != name:
        #     data_x, data_y = self.build_sequences(text=v['capacity'], window_size=window_size)
        #     train_x, train_y = np.r_[train_x, data_x], np.r_[train_y, data_y]

        # return train_x, train_y, list(train_data), list(test_data)

    def rul_train_test(self, data_dict, train_name, test_name, seq_len, label_len, pre_len):
        # data_sequence = data_dict[name]['capacity']
        # train_data, test_data = data_sequence[:window_size + 1], data_sequence[window_size + 1:]
        # train_x, train_y = self.build_sequences(text=train_data, window_size=window_size)
        test_x = []
        test_y = []
        test_cycle_x = []
        test_cycle_y = []
        pre_index = []
        for k, v in data_dict.items():
            if k == train_name:
                # start_point = int(len(v['capacity'] - seq_len - pre_len + 1) * 0.5)
                # data_x, data_y, cycle_x, cycle_y = self.build_sequences(text=v['capacity'], window_size=16)
                # data_x, data_y, cycle_x, cycle_y = self.indirect_sequences(v[['c_voltage_mean', 'c_voltage_std',
                #                                                               'd_voltage_mean', 'd_voltage_std']],
                #                                                            v[['indirect_d_peak_IC', 'SoH', 'capacity']],
                #                                                            seq_len, label_len, pre_len)
                data_x, data_y, cycle_x = self.KAN_sequences(v[['c_voltage_mean', 'c_voltage_std',
                                                                'd_voltage_mean', 'd_voltage_std',
                                                                'indirect_peak_IC', 'SoH', 'indirect_d_peak_IC']],
                                                             v[['capacity']])
                cycle_y = cycle_x
                # start_point = int(len(data_y) * 0.5)

                # train_x, train_y, train_cycle_x, train_cycle_y = (data_x[:start_point], data_y[:start_point],
                #                                                   cycle_x[:start_point], cycle_y[:start_point])
                train_x, train_y, train_cycle_x, train_cycle_y = (data_x, data_y, cycle_x, cycle_y)

                # pre_index = [i + start_point + seq_len for i in range(int(len(test_y) / 24) * 24)]
                # pre_index = [i + start_point + seq_len for i in range(len(test_y))]
                # pre_index = [i + start_point + window_size for i in range(len(test_y))]
            elif k == test_name:
                test_x, test_y, cycle_x = self.KAN_sequences(v[['c_voltage_mean', 'c_voltage_std',
                                                                'd_voltage_mean', 'd_voltage_std',
                                                                'indirect_peak_IC', 'SoH', 'indirect_d_peak_IC']],
                                                             v[['capacity']])
                test_cycle_x = cycle_x
                test_cycle_y = cycle_x

                pre_index = [i + seq_len for i in range(int(len(test_y) / 24) * 24)]
                # pre_index = [i + start_point + seq_len for i in range(len(test_y))]
                # pre_index = [i + start_point + window_size for i in range(len(test_y))]
        return train_x, train_y, test_x, test_y, pre_index, train_cycle_x, train_cycle_y, test_cycle_x, test_cycle_y
        # if k != name:
        #     data_x, data_y = self.build_sequences(text=v['capacity'], window_size=window_size)
        #     train_x, train_y = np.r_[train_x, data_x], np.r_[train_y, data_y]

        # return train_x, train_y, list(train_data), list(test_data)

    def llm_train_test(self, data_dict, name, seq_len, label_len, pre_len):
        for k, v in data_dict.items():
            if k == name:
                data_x, data_y, cycle_x, cycle_y = self.build_sequences(text=v[['c_voltage_mean', 'c_voltage_std',
                                                                                'd_voltage_mean', 'd_voltage_std',
                                                                                'indirect_peak_IC', 'SoH',
                                                                                'indirect_d_peak_IC']],
                                                                        window_size=seq_len, label_len=label_len,
                                                                        pre_len=pre_len)
                start_point = int(len(data_y) * 0.5)

                train_x, train_y, train_cycle_x, train_cycle_y = (data_x[:start_point], data_y[:start_point],
                                                                  cycle_x[:start_point], cycle_y[:start_point])
                test_x, test_y, test_cycle_x, test_cycle_y = (data_x[start_point:], data_y[start_point:],
                                                              cycle_x[start_point:], cycle_y[start_point:])

                pre_index = [i + start_point + seq_len for i in range(int(len(test_y) / 4) * 4)]
                return train_x, train_y, test_x, test_y, pre_index, train_cycle_x, train_cycle_y, test_cycle_x, test_cycle_y

    def get_kan_llm_test(self, data_dict, name, seq_len, label_len, pre_len):
        # data_sequence = data_dict[name]['capacity']
        # train_data, test_data = data_sequence[:window_size + 1], data_sequence[window_size + 1:]
        # train_x, train_y = self.build_sequences(text=train_data, window_size=window_size)
        for k, v in data_dict.items():
            if k == name:
                data_x, data_y, data_cycle_x, data_cycle_y = self.indirect_sequences(
                    v[['c_voltage_mean', 'c_voltage_std', 'd_voltage_mean', 'd_voltage_std']],
                    v[['capacity']],
                    seq_len, label_len, pre_len)

                start_point = int(len(data_x) * 0.1)

                pre_index = [i + seq_len for i in range(len(data_x) + seq_len)]
                # pre_index = [i + start_point + seq_len for i in range(len(test_y))]
                # pre_index = [i + start_point + window_size for i in range(len(test_y))]
        return (torch.from_numpy(data_x[:start_point]), torch.from_numpy(data_y[:start_point]),
                torch.from_numpy(data_cycle_x[:start_point]), torch.from_numpy(data_cycle_y[:start_point]),
                torch.from_numpy(data_x[start_point:][::pre_len]), torch.from_numpy(data_y[start_point:][::pre_len]),
                pre_index[start_point:],
                torch.from_numpy(data_cycle_x[start_point:][::pre_len]),
                torch.from_numpy(data_cycle_y[start_point:][::pre_len]))
        # if k != name:
        #     data_x, data_y = self.build_sequences(text=v['capacity'], window_size=window_size)
        #     train_x, train_y = np.r_[train_x, data_x], np.r_[train_y, data_y]

        # return train_x, train_y, list(train_data), list(test_data)
