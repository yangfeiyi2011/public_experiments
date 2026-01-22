import csv

import numpy as np
import logging
from scipy.interpolate import interp1d


class RulHandler():
    def __init__(self):
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)

    def prepare_y_future(self, battery_names, battery_n_cycle, y_soh, current, time, capacity_threshold=None,
                         allow_negative_future=False, capacity=None):
        cycle_lenght = current.shape[1]
        battery_range_step = [x * cycle_lenght for x in battery_n_cycle]
        self.logger.info("battery step: {}".format(battery_n_cycle))
        self.logger.info("battery ranges: {}".format(battery_range_step))

        if capacity is None:
            battery_nominal_capacity = [float(name.split("-")[2]) for name in battery_names]
        else:
            # battery_nominal_capacity = [capacity for name in battery_names]
            battery_nominal_capacity = capacity
        current = current.ravel()
        time = time.ravel()
        capacity_integral_train = []
        a = 0
        for battery_index, b in enumerate(battery_range_step):
            self.logger.info("processing range {} - {}".format(a, b))
            integral_sum = 0
            pre_i = a
            for i in range(a, b, cycle_lenght):
                integral = np.trapz(
                    y=current[pre_i:i][current[pre_i:i] > 0],
                    x=time[pre_i:i][current[pre_i:i] > 0])
                integral_sum += integral
                pre_i = i
                capacity_integral_train.append(integral_sum / battery_nominal_capacity[battery_index])
            a = b
        capacity_integral_train = np.array(capacity_integral_train)
        self.logger.info("Train integral: {}".format(capacity_integral_train.shape))

        y_future = []
        a = 0
        for battery_index, b in enumerate(battery_n_cycle):
            self.logger.info("processing range {} - {}".format(a, b))
            if capacity_threshold is None:
                index = b - 1
            else:
                index = np.argmax(y_soh[a:b] < capacity_threshold[battery_index]) + a
                if index == a:
                    index = b - 1
            self.logger.info("threshold index: {}".format(index))
            for i in range(a, b):
                if not allow_negative_future:
                    y = capacity_integral_train[index] - capacity_integral_train[i] if i < index else 0
                else:
                    y = capacity_integral_train[index] - capacity_integral_train[i]
                y_future.append(y)
            a = b
        y_future = np.array(y_future)
        self.logger.info("y future: {}".format(y_future.shape))

        y_with_future = np.column_stack((capacity_integral_train, y_future))
        self.logger.info("y with future: {}".format(y_with_future.shape))
        return y_with_future

    def capacity_windows(self, capacities, windows=16):
        capacities_x = np.array([])
        capacities_y = np.array([])
        cycle_x = np.array([])
        cycle_y = np.array([])
        battery_index = []
        index = 0
        for capacity in capacities:
            capacity = np.array(capacity)
            train_capacity_x = np.array([])
            train_capacity_y = np.array([])
            cycle_x_single = np.array([])
            cycle_y_single = np.array([])
            for i in range(0, capacity.shape[0] - windows - 1, 1):
                if i == 0:
                    train_capacity_x = capacity[i:i + windows]
                    cycle_x_single = np.linspace(i, i + windows - 1, windows)
                    train_capacity_y = capacity[i + 1:i + windows + 1]
                    cycle_y_single = np.linspace(i + 1, i + windows, windows)
                else:
                    train_capacity_x = np.vstack((train_capacity_x, capacity[i:i + windows]))
                    cycle_x_single = np.vstack((cycle_x_single, np.linspace(i, i + windows - 1, windows)))
                    train_capacity_y = np.vstack((train_capacity_y, capacity[i + 1:i + windows + 1]))
                    cycle_y_single = np.vstack((cycle_y_single, np.linspace(i + 1, i + windows, windows)))
            # train_capacity_x = (train_capacity_x-np.min(train_capacity_x)) / (NOMINAL_CAPACITY[index]-np.min(train_capacity_x))
            # train_capacity_y = (train_capacity_y-np.min(train_capacity_y)) / (NOMINAL_CAPACITY[index]-np.min(train_capacity_y))
            if index == 0:
                capacities_x = train_capacity_x
                capacities_y = train_capacity_y
                cycle_x = cycle_x_single
                cycle_y = cycle_y_single
            else:
                capacities_x = np.vstack((capacities_x, train_capacity_x))
                capacities_y = np.vstack((capacities_y, train_capacity_y))
                cycle_x = np.vstack((cycle_x, cycle_x_single))
                cycle_y = np.vstack((cycle_y, cycle_y_single))
            battery_index.append(len(capacities_x))
            index += 1
        # capacities_x = (capacities_x-np.min(capacities_x)) / (NOMINAL_CAPACITY[index]-np.min(capacities_x))
        # capacities_x = (capacities_x-np.min(capacities_x)) / (NOMINAL_CAPACITY[index]-np.min(capacities_x))
        return capacities_x.reshape(capacities_x.shape[0], capacities_x.shape[1], 1), capacities_y.reshape(
            capacities_y.shape[0], capacities_y.shape[1], 1), battery_index, cycle_x, cycle_y

    def alone_capacity_windows(self, capacity, windows=16):
        capacity = np.array(capacity)
        capacity_x = np.array([])
        capacity_y = np.array([])
        cycle_x = np.array([])
        cycle_y = np.array([])
        for i in range(0, capacity.shape[0] - windows - 1, 1):
            if i == 0:
                capacity_x = capacity[i:i + windows]
                cycle_x = np.linspace(i, i + windows - 1, windows)
                capacity_y = capacity[i + 1:i + windows + 1]
                cycle_y = np.linspace(i + 1, i + windows, windows)
            else:
                capacity_x = np.vstack((capacity_x, capacity[i:i + windows]))
                cycle_x = np.vstack((cycle_x, np.linspace(i, i + windows - 1, windows)))
                capacity_y = np.vstack((capacity_y, capacity[i + 1:i + windows + 1]))
                cycle_y = np.vstack((cycle_y, np.linspace(i + 1, i + windows, windows)))
        return (capacity_x.reshape(capacity_x.shape[0], capacity_x.shape[1], 1), capacity_y.reshape(
            capacity_y.shape[0], capacity_y.shape[1], 1), cycle_x.reshape(cycle_x.shape[0], cycle_x.shape[1], 1),
                cycle_y.reshape((cycle_y.shape[0], cycle_y.shape[1], 1)))

    def _to_padded_numpy(self, l, shape):
        padded_array = np.zeros(shape)
        for i, j in enumerate(l):
            padded_array[i][0:len(j)] = j
        return padded_array

    def down_sample(self, train_x, time_stamp, alignment=8000):
        # 示例输入
        mask = (train_x.sum(axis=-1) != 0)  # 如果数据是0，表示时间步无效

        # 找到全局最小、最大时间戳
        global_min_time = np.min(time_stamp[mask])
        global_max_time = np.max(time_stamp[mask])

        # 设定统一的对齐时间戳网格
        aligned_time_grid = np.linspace(global_min_time, global_max_time, num=alignment)  # 对齐到1000个时间步

        aligned_data = np.zeros((train_x.shape[0], alignment, train_x.shape[2]))  # 新的对齐后的数据
        for i in range(train_x.shape[0]):
            # 获取有效的时间戳和对应的数据
            valid_times = time_stamp[i][mask[i]]
            valid_data = train_x[i][mask[i]]

            # 使用插值将每个样本对齐到全局时间网格
            if len(valid_times) > 1:  # 至少要有两个时间点才能插值
                interp_func = interp1d(valid_times, valid_data, axis=0, fill_value="extrapolate")
                aligned_data[i] = interp_func(aligned_time_grid)

        # 计算数据的差分，作为变化率的简单估计
        diffs = np.abs(np.diff(aligned_data, axis=1))  # 差分计算
        importance = np.mean(diffs, axis=-1)  # 对三个特征取平均作为重要性

        # 根据重要性进行下采样
        sampled_data = np.zeros((train_x.shape[0], 250, train_x.shape[2]))  # 假设要下采样到500个时间步
        for i in range(train_x.shape[0]):
            # 根据重要性选择时间步下标
            important_indices = np.argsort(importance[i])[-250:]  # 选取重要性最大的500个时间步
            important_indices = np.sort(important_indices)  # 保持时间顺序
            sampled_data[i] = aligned_data[i, important_indices]
        # with open('sampled_data.csv', 'w', newline='') as f:
        #     writer = csv.writer(f)
        #     writer.writerows(sampled_data)
        return sampled_data

    def compress_cycle(self, train_x, test_x):
        train_x[train_x == 0] = np.nan
        new_train = np.empty((train_x.shape[0], train_x.shape[2], 2))
        for i in range(train_x.shape[2]):
            for x in range(train_x.shape[0]):  # full matrix takes too much RAM for in place mean/std
                new_train[x, i, 0] = np.nanmean(train_x[x, :, i])
                new_train[x, i, 1] = np.nanstd(train_x[x, :, i])
        new_train = new_train.reshape((train_x.shape[0], train_x.shape[2] * 2))

        test_x[test_x == 0] = np.nan
        new_test = np.empty((test_x.shape[0], test_x.shape[2], 2))
        for i in range(test_x.shape[2]):
            for x in range(test_x.shape[0]):  # full matrix takes too much RAM for in place mean/std
                new_test[x, i, 0] = np.nanmean(test_x[x, :, i])
                new_test[x, i, 1] = np.nanstd(test_x[x, :, i])
        new_test = new_test.reshape((test_x.shape[0], test_x.shape[2] * 2))

        self.logger.info("new compact train x: {}, new compact test x: {}".format(new_train.shape, new_test.shape))
        return new_train, new_test

    def battery_life_to_time_series(self, x, n_cycle, battery_range_cycle):
        series = np.zeros((x.shape[0], n_cycle, x.shape[1]))
        a = 0
        for b in battery_range_cycle:
            for i in range(a, b):
                bounded_a = max(a, i + 1 - n_cycle)
                series[i, 0:i + 1 - bounded_a] = x[bounded_a:i + 1]
            a = b
        self.logger.info("x time serie shape: {}".format(series.shape))
        return series

    def delete_initial(self, x, y, battery_range, soh, warmup):
        new_range = [x - warmup * (i + 1) for i, x in enumerate(battery_range)]
        battery_range = np.insert(battery_range[:-1], 0, [0])
        indexes = [int(x + i) for x in battery_range for i in range(warmup)]
        x = np.delete(x, indexes, axis=0)
        y = np.delete(y, indexes, axis=0)
        soh = np.delete(soh.flatten(), indexes, axis=0)
        self.logger.info("x with warmup: {}, y with warmup: {}".format(x.shape, y.shape))
        return x, y, new_range, soh

    def limit_zeros(self, x, y, battery_range, soh, limit=1):
        indexes = []
        new_range = []
        a = 0
        removed = 0
        for b in battery_range:
            # np.where(condition, x, y)函数返回满足条件(condition)的元素在x中的对应值，不满足条件的元素在y中的对应值
            zeros = np.where(y[a:b, 1] == 0)[0]
            zeros = zeros + a
            indexes.extend(zeros[limit:].tolist())
            removed = removed + len(zeros[limit:])
            new_range.append(b - removed)
            a = b
        x = np.delete(x, indexes, axis=0)
        y = np.delete(y, indexes, axis=0)
        soh = np.delete(soh.flatten(), indexes, axis=0)
        self.logger.info("x with limit: {}, y with limit: {}".format(x.shape, y.shape))
        # self.logger.info(f"deleted indexes: {indexes}")
        return x, y, new_range, soh

    def unify_datasets(self, x, y, battery_range, soh, m_x, m_y, m_battery_range, m_soh):
        m_battery_range = m_battery_range + battery_range[-1]
        x = np.concatenate((x, m_x))
        y = np.concatenate((y, m_y))
        battery_range = np.concatenate((battery_range, m_battery_range))
        soh = np.concatenate((soh.flatten(), m_soh))

        self.logger.info('''Unified x: %s, unified y : %s, unified battery range: %s''' %
                         (x.shape, y.shape, battery_range))

        return (x, y, battery_range, soh)

    class Normalization():
        def fit(self, train):
            if len(train.shape) == 1:
                self.case = 1
                self.min = min(train)
                self.max = max(train)
            elif len(train.shape) == 2:
                self.case = 2
                self.min = [min(train[:, i]) for i in range(train.shape[1])]
                self.max = [max(train[:, i]) for i in range(train.shape[1])]
            elif len(train.shape) == 3:
                self.case = 3
                self.min = [train[:, :, i].min() for i in range(train.shape[2])]
                self.max = [train[:, :, i].max() for i in range(train.shape[2])]

        def normalize(self, data):
            if self.case == 1:
                data = (data - self.min) / (self.max - self.min)
            elif self.case == 2:
                for i in range(data.shape[1]):
                    data[:, i] = (data[:, i] - self.min[i]) / (self.max[i] - self.min[i])
            elif self.case == 3:
                for i in range(data.shape[2]):
                    data[:, :, i] = (data[:, :, i] - self.min[i]) / (self.max[i] - self.min[i])
            return data

        def fit_and_normalize(self, train, test, val=None):
            self.fit(train)
            if val is not None:
                return self.normalize(train), self.normalize(test), self.normalize(val)
            else:
                return self.normalize(train), self.normalize(test)

        def denormalize(self, a):
            if self.case == 1:
                a = a * (self.max - self.min) + self.min
            elif self.case == 2:
                for i in range(a.shape[1]):
                    a[:, i] = a[:, i] * (self.max[i] - self.min[i]) + self.min[i]
            elif self.case == 3:
                for i in range(a.shape[2]):
                    a[:, :, i] = a[:, :, i] * (self.max[i] - self.min[i]) + self.min[i]
            return a


if __name__ == '__main__':
    import subprocess

    # 运行另一个 Python 文件
    subprocess.run(["python", "another_file.py"])
