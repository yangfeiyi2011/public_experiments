import numpy as np
import pandas as pd
import logging
import plotly.graph_objects as go
from sklearn.preprocessing import MinMaxScaler
from datetime import datetime, timedelta
import scipy.io
import copy
import threading

from data_provider.prepare_rul_data import RulHandler

DATA_PATH = 'dataset/nasa/'
NOMINAL_CAPACITY = 2.0


class NasaRandomizedData():
    def __init__(self, base_path="./"):
        self.path = base_path + DATA_PATH
        self.logger = logging.getLogger()

    def get_discharge_whole_cycle_future(self, train_names, test_names, validation_names=None):
        self.logger.info("Loading train data...")
        # (train_x, train_y, battery_n_cycle_train,
        #  time_train, current_train) = self._get_data(train_names)
        (train_x, train_y, battery_n_cycle_train,
         time_train, time_stamp_train, current_train) = self._get_data_rul(train_names)
        self.logger.info("Loading test data...")
        (test_x, test_y, battery_n_cycle_test,
         time_test, time_stamp_test, current_test) = self._get_data_rul(test_names)
        if validation_names is not None:
            self.logger.info("Loading validation data...")
            (validation_x, validation_y, battery_n_cycle_validation,
             time_validation, time_stamp_validation, current_validation) = self._get_data_rul(validation_names)

        self.logger.info('''Train x: %s, train y soh: %s | Test x: %s, test y soh: %s | 
                            battery n cycle train: %s, battery n cycle test: %s, 
                            time train: %s, time test: %s |
                            raw current train: %s, raw current test: %s |
                            ''' %
                         (train_x.shape, train_y.shape, test_x.shape, test_y.shape,
                          battery_n_cycle_train.shape, battery_n_cycle_test.shape,
                          time_train.shape, time_test.shape,
                          current_train.shape, current_test.shape))
        if validation_names is not None:
            self.logger.info('''Validation x: %s, validation y soh: %s | 
                                battery n cycle validation: %s, 
                                time validation: %s ,
                                raw current validation: %s |
                                ''' %
                             (validation_x.shape, validation_y.shape,
                              battery_n_cycle_validation.shape,
                              time_validation.shape,
                              current_validation.shape))
            return (train_x, train_y, test_x, test_y,
                    battery_n_cycle_train, battery_n_cycle_test,
                    time_train,time_stamp_train, time_test,time_stamp_test,
                    current_train, current_test,

                    validation_x, validation_y,
                    battery_n_cycle_validation,
                    time_validation, time_stamp_validation, current_validation)

        return (train_x, train_y, test_x, test_y,
                battery_n_cycle_train, battery_n_cycle_test,
                time_train, time_test,time_stamp_train,time_stamp_test,
                current_train, current_test)

    def _get_data_rul(self, names):
        cycle_x = []
        cycle_y = []
        battery_n_cycle = []
        time = []
        time_stamp = []
        current = []
        n_cycles = 0
        max_step = 0
        for name in names:
            self.logger.info("Processing file %s" % name)
            # print(self.path + name)
            raw_data = scipy.io.loadmat(self.path + name)[name.split('.')[0]]['cycle'][0][0][0]
            cycle = pd.DataFrame(raw_data)

            # 删除type列中值为''impedance''的行
            cycle = cycle[cycle['type'] != 'impedance']
            # 重置索引
            cycle.reset_index(drop=True, inplace=True)
            if cycle.loc[len(cycle)-1, 'type'] != 'discharge':
                cycle = cycle.drop(cycle.index[-1])
            cycle_num = 0
            cycle['cycle'] = cycle_num
            current_type = cycle.loc[0, 'type']

            for index in range(1, len(cycle.index)):
                if current_type == "discharge":
                    cycle_num += 1
                current_type = cycle.loc[index, 'type']
                cycle.loc[index, 'cycle'] = cycle_num

            for x in set(cycle["cycle"]):
                cycle_len = len(cycle.loc[cycle["cycle"] == x, "data"])
                cycle_index = pd.DataFrame(cycle.loc[cycle["cycle"] == x, "data"]).index[0]
                cycle_sub = pd.DataFrame(cycle.loc[cycle["cycle"] == x, "data"][cycle_len - 1 + cycle_index][0])
                cycle_sub = cycle_sub.drop(cycle_sub.columns[[3, 4]], axis=1)
                try:
                    cycle_y.append(cycle_sub.loc[0, 'Capacity'])
                except:
                    self.logger.error("x cycle is %d" % x)
                for i in range(0, cycle_len - 1):
                    temp = pd.DataFrame(cycle.loc[cycle["cycle"] == x, "data"][i + cycle_index][0])
                    temp = temp.drop(temp.columns[[3, 4]], axis=1)
                    cycle_sub = pd.concat([temp, cycle_sub], ignore_index=True)
                try:
                    cycle_x.append(np.column_stack([
                        np.hstack(cycle_sub.loc[:, "Voltage_measured"].to_numpy().flatten()).flatten(),
                        np.hstack(cycle_sub.loc[:, "Current_measured"].to_numpy().flatten()).flatten(),
                        np.hstack(cycle_sub.loc[:, "Temperature_measured"].to_numpy().flatten()).flatten()]))
                except:
                    self.logger.error("x cycle is %d" % x)
                n_cycles += 1
                step_time = cycle_sub.loc[0, "Time"].flatten()
                for i in range(1, cycle_len):
                    step_time = np.hstack((step_time, cycle_sub.loc[i, "Time"].flatten()+step_time[-1]))
                time.append(step_time / 3600)
                time_stamp.append(step_time)
                current.append(np.hstack(cycle_sub.loc[:, "Current_measured"].to_numpy().flatten()).flatten())
                max_step = max([max_step, cycle_x[-1].shape[0]])


            battery_n_cycle.append(n_cycles)

        cycle_x = self._to_padded_numpy(cycle_x, [len(cycle_x), max_step, len(cycle_x[0][0])])
        cycle_y = np.array(cycle_y)
        battery_n_cycle = np.array(battery_n_cycle)
        time = self._to_padded_numpy(time, [len(time), max_step])
        time_stamp = self._to_padded_numpy(time_stamp, [len(time_stamp), max_step])
        current = self._to_padded_numpy(current, [len(current), max_step])

        return cycle_x, cycle_y, battery_n_cycle, time, time_stamp, current

    def get_capacity(self, names):
        train_y = []
        for name in names:
            cycle_y = []
            self.logger.info("Processing file %s" % name)
            # print(self.path + name)
            raw_data = scipy.io.loadmat(self.path + name)[name.split('.')[0]]['cycle'][0][0][0]
            cycle = pd.DataFrame(raw_data)

            # 删除type列中值为''impedance''的行
            cycle = cycle[cycle['type'] != 'impedance']
            # 重置索引
            cycle.reset_index(drop=True, inplace=True)
            if cycle.loc[len(cycle)-1, 'type'] != 'discharge':
                cycle = cycle.drop(cycle.index[-1])
            cycle_num = 0
            cycle['cycle'] = cycle_num
            current_type = cycle.loc[0, 'type']

            for index in range(1, len(cycle.index)):
                if current_type == "discharge":
                    cycle_num += 1
                current_type = cycle.loc[index, 'type']
                cycle.loc[index, 'cycle'] = cycle_num

            for x in set(cycle["cycle"]):
                cycle_len = len(cycle.loc[cycle["cycle"] == x, "data"])
                cycle_index = pd.DataFrame(cycle.loc[cycle["cycle"] == x, "data"]).index[0]
                cycle_sub = pd.DataFrame(cycle.loc[cycle["cycle"] == x, "data"][cycle_len - 1 + cycle_index][0])
                cycle_sub = cycle_sub.drop(cycle_sub.columns[[3, 4]], axis=1)
                try:
                    cycle_y.append(cycle_sub.loc[0, 'Capacity'][0][0])
                except:
                    self.logger.error("x cycle is %d" % x)
            train_y.append(cycle_y)
        return train_y


    def _to_padded_numpy(self, l, shape):
        padded_array = np.zeros(shape)
        for i, j in enumerate(l):
            padded_array[i][0:len(j)] = j
        return padded_array

