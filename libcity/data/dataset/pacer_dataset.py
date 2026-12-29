import os
import numpy as np
from fastdtw import fastdtw
from tqdm import tqdm
from libcity.data.dataset import TrafficStatePointDataset
from libcity.data.utils import generate_dataloader
from tslearn.clustering import TimeSeriesKMeans, KShape


class PACERDataset(TrafficStatePointDataset):

    def __init__(self, config):
        self.type_short_path = config.get('type_short_path', 'hop')
        super().__init__(config)
        # Opt-in causal lag anchors (e.g. [288, 2016] = yesterday / last week at
        # the same time of day). `parameters_str` does not encode them, so the
        # cache name needs its own suffix or a stale non-anchor cache is reused.
        self.lag_anchors = list(config.get('lag_anchors', []) or [])
        lag_suffix = '' if not self.lag_anchors else \
            '_lag' + '-'.join(str(l) for l in self.lag_anchors)
        self.cache_file_name = os.path.join('./libcity/cache/dataset_cache/',
                                            'pacer_point_based_{}{}.npz'.format(
                                                self.parameters_str, lag_suffix))
        self.points_per_hour = 3600 // self.time_intervals
        self.dtw_matrix = self._get_dtw()
        self.points_per_day = 24 * 3600 // self.time_intervals
        self.cand_key_days = config.get("cand_key_days", 14)
        self.s_attn_size = config.get("s_attn_size", 3)
        self.n_cluster = config.get("n_cluster", 16)
        self.cluster_max_iter = config.get("cluster_max_iter", 5)
        self.cluster_method = config.get("cluster_method", "kshape")

    def _generate_input_data(self, df):
        """Build the input window, optionally with causal lag-anchor channels.

        Why: the stock window is 12 contiguous steps and temporal attention
        is global over exactly those 12 slots, so the model can never
        see "yesterday / last week, same time of day". The tod/dow embeddings
        supply the *average* daily profile but not the day-specific realisation.

        Layout with anchors on: [flow, anchor_0..anchor_{n-1}, tod, dow x7],
        matching `input_dim = output_dim + len(lag_anchors)`.

        For each lag L the anchor series' slot i holds the value at
        `t + 1 - L + i` -- exactly the anchor for output horizon `i + 1`. Every
        such time is `<= t + output_window - L < t` for `L > output_window`, so
        the construction stays strictly causal. Indices before the start of the
        record are clamped to 0, which keeps the sample grid (and therefore the
        train/val/test boundaries) identical to the no-anchor control.
        """
        if not self.lag_anchors:
            return super()._generate_input_data(df)

        num_samples = df.shape[0]
        x_offsets = np.sort(np.concatenate((np.arange(-self.input_window + 1, 1, 1),)))
        y_offsets = np.sort(np.arange(1, self.output_window + 1, 1))
        grid = np.arange(abs(min(x_offsets)), num_samples - abs(max(y_offsets)))

        dense = df[grid[:, None] + x_offsets[None, :], ...]
        anchors = []
        for lag in self.lag_anchors:
            offs = np.arange(1 - lag, 1 - lag + self.output_window)
            idx = np.clip(grid[:, None] + offs[None, :], 0, num_samples - 1)
            anchors.append(df[idx, ..., :self.output_dim])
        x = np.concatenate(
            [dense[..., :self.output_dim], *anchors, dense[..., self.output_dim:]], axis=-1)
        del dense, anchors
        y = df[grid[:, None] + y_offsets[None, :], ...]
        return x, y

    def _get_dtw(self):
        cache_path = './libcity/cache/dataset_cache/dtw_' + self.dataset + '.npy'
        for ind, filename in enumerate(self.data_files):
            if ind == 0:
                df = self._load_dyna(filename)
            else:
                df = np.concatenate((df, self._load_dyna(filename)), axis=0)
        if not os.path.exists(cache_path):
            data_mean = np.mean(
                [df[24 * self.points_per_hour * i: 24 * self.points_per_hour * (i + 1)]
                 for i in range(df.shape[0] // (24 * self.points_per_hour))], axis=0)
            dtw_distance = np.zeros((self.num_nodes, self.num_nodes))
            for i in tqdm(range(self.num_nodes)):
                for j in range(i, self.num_nodes):
                    dtw_distance[i][j], _ = fastdtw(data_mean[:, i, :], data_mean[:, j, :], radius=6)
            for i in range(self.num_nodes):
                for j in range(i):
                    dtw_distance[i][j] = dtw_distance[j][i]
            np.save(cache_path, dtw_distance)
        dtw_matrix = np.load(cache_path)
        self._logger.info('Load DTW matrix from {}'.format(cache_path))
        return dtw_matrix

    def _load_rel(self):
        self.sd_mx = None
        super()._load_rel()
        self._logger.info('Max adj_mx value = {}'.format(self.adj_mx.max()))
        self.sh_mx = self.adj_mx.copy()
        if self.type_short_path == 'hop':
            cache_file = '{}.npy'.format(self.dataset)
            if os.path.exists(cache_file):
                # Cache written by an earlier run (identical Floyd-Warshall
                # recoining); skip the O(N^3) recompute entirely.
                self.sh_mx = np.load(cache_file)
                self._logger.info('Load short-path hop matrix from {}'.format(cache_file))
            else:
                # Vectorized Floyd-Warshall with 511 = "no path" sentinel.
                # Row/column-wise k = 0..N-1 relaxation over full matrices,
                # matching the original triple loop exactly (including the
                # 511 cap), but ~10^4x faster for large N (PeMS07: 883 nodes).
                sh = self.sh_mx.astype(np.float64)
                sh[sh > 0] = 1
                sh[sh == 0] = 511
                np.fill_diagonal(sh, 0)
                N = self.num_nodes
                for k in range(N):
                    via = sh[:, k:k+1] + sh[k:k+1, :]
                    sh = np.minimum(sh, via)
                    np.minimum(sh, 511.0, out=sh)
                self.sh_mx = sh.astype(np.float64)
                np.save(cache_file, self.sh_mx)

    def _calculate_adjacency_matrix(self):
        self._logger.info("Start Calculate the weight by Gauss kernel!")
        self.sd_mx = self.adj_mx.copy()
        distances = self.adj_mx[~np.isinf(self.adj_mx)].flatten()
        std = distances.std()
        self.adj_mx = np.exp(-np.square(self.adj_mx / std))
        self.adj_mx[self.adj_mx < self.weight_adj_epsilon] = 0
        if self.type_short_path == 'dist':
            self.sd_mx[self.adj_mx == 0] = np.inf
            for k in range(self.num_nodes):
                for i in range(self.num_nodes):
                    for j in range(self.num_nodes):
                        self.sd_mx[i, j] = min(self.sd_mx[i, j], self.sd_mx[i, k] + self.sd_mx[k, j])

    def get_data(self):
        x_train, y_train, x_val, y_val, x_test, y_test = [], [], [], [], [], []
        if self.data is None:
            self.data = {}
            if self.cache_dataset and os.path.exists(self.cache_file_name):
                x_train, y_train, x_val, y_val, x_test, y_test = self._load_cache_train_val_test()
            else:
                x_train, y_train, x_val, y_val, x_test, y_test = self._generate_train_val_test()
        self.feature_dim = x_train.shape[-1]
        self.ext_dim = self.feature_dim - self.output_dim
        # Extra traffic channels beyond the prediction target (e.g. occupancy /
        # speed) occupy columns [output_dim : n_data_col]; time(1)+day(7) one-hots
        # come after them. The model's DataEmbedding reads time/day at fixed
        # indices [input_dim : input_dim+8] (input_dim = n_data_col), so ONLY the
        # extra traffic channels may be re-scaled — time/day must stay in their
        # original range (time_in_day is multiplied by minute_size to build an
        # embedding index).
        n_data_col = (len(self.data_col) if isinstance(self.data_col, list)
                      else (0 if self.data_col == '' else 1))
        self.traffic_ext_dim = max(0, n_data_col - self.output_dim)
        self.scaler = self._get_scalar(self.scaler_type,
                                       x_train[..., :self.output_dim], y_train[..., :self.output_dim])
        x_train[..., :self.output_dim] = self.scaler.transform(x_train[..., :self.output_dim])
        y_train[..., :self.output_dim] = self.scaler.transform(y_train[..., :self.output_dim])
        x_val[..., :self.output_dim] = self.scaler.transform(x_val[..., :self.output_dim])
        y_val[..., :self.output_dim] = self.scaler.transform(y_val[..., :self.output_dim])
        x_test[..., :self.output_dim] = self.scaler.transform(x_test[..., :self.output_dim])
        y_test[..., :self.output_dim] = self.scaler.transform(y_test[..., :self.output_dim])
        if self.traffic_ext_dim > 0:
            sl = slice(self.output_dim, self.output_dim + self.traffic_ext_dim)
            self.ext_scaler = self._get_scalar(self.ext_scaler_type, x_train[..., sl], y_train[..., sl])
            if self.normal_external:
                x_train[..., sl] = self.ext_scaler.transform(x_train[..., sl])
                y_train[..., sl] = self.ext_scaler.transform(y_train[..., sl])
                x_val[..., sl] = self.ext_scaler.transform(x_val[..., sl])
                y_val[..., sl] = self.ext_scaler.transform(y_val[..., sl])
                x_test[..., sl] = self.ext_scaler.transform(x_test[..., sl])
                y_test[..., sl] = self.ext_scaler.transform(y_test[..., sl])
        else:
            # Backward compat: single-channel configs scale all ext dims as before.
            self.ext_scaler = self._get_scalar(self.ext_scaler_type,
                                               x_train[..., self.output_dim:], y_train[..., self.output_dim:])
            if self.normal_external:
                x_train[..., self.output_dim:] = self.ext_scaler.transform(x_train[..., self.output_dim:])
                y_train[..., self.output_dim:] = self.ext_scaler.transform(y_train[..., self.output_dim:])
                x_val[..., self.output_dim:] = self.ext_scaler.transform(x_val[..., self.output_dim:])
                y_val[..., self.output_dim:] = self.ext_scaler.transform(y_val[..., self.output_dim:])
                x_test[..., self.output_dim:] = self.ext_scaler.transform(x_test[..., self.output_dim:])
                y_test[..., self.output_dim:] = self.ext_scaler.transform(y_test[..., self.output_dim:])
        if self.lag_anchors:
            # Anchors are the same physical quantity as the target, so they take
            # the target's scaler. Sliced one channel at a time to keep the
            # (S, T, N, 1) shape the scaler was fitted on.
            for k in range(len(self.lag_anchors)):
                j = self.output_dim + k
                for arr in (x_train, x_val, x_test):
                    arr[..., j:j + 1] = self.scaler.transform(arr[..., j:j + 1])
        train_data = list(zip(x_train, y_train))
        eval_data = list(zip(x_val, y_val))
        test_data = list(zip(x_test, y_test))
        self.train_dataloader, self.eval_dataloader, self.test_dataloader = \
            generate_dataloader(train_data, eval_data, test_data, self.feature_name,
                                self.batch_size, self.num_workers, pad_with_last_sample=self.pad_with_last_sample,
                                distributed=self.distributed)
        self.num_batches = len(self.train_dataloader)
        self.pattern_key_file = os.path.join(
            './libcity/cache/dataset_cache/', 'pattern_keys_{}_{}_{}_{}_{}_{}'.format(
                self.cluster_method, self.dataset, self.cand_key_days, self.s_attn_size, self.n_cluster, self.cluster_max_iter))
        if not os.path.exists(self.pattern_key_file + '.npy'):
            cand_key_time_steps = self.cand_key_days * self.points_per_day
            pattern_cand_keys = x_train[:cand_key_time_steps, :self.s_attn_size, :, :self.output_dim].swapaxes(1, 2).reshape(-1, self.s_attn_size, self.output_dim)
            self._logger.info("Clustering...")
            if self.cluster_method == "kshape":
                km = KShape(n_clusters=self.n_cluster, max_iter=self.cluster_max_iter).fit(pattern_cand_keys)
            else:
                km = TimeSeriesKMeans(n_clusters=self.n_cluster, metric="softdtw", max_iter=self.cluster_max_iter).fit(pattern_cand_keys)
            self.pattern_keys = km.cluster_centers_
            np.save(self.pattern_key_file, self.pattern_keys)
            self._logger.info("Saved at file " + self.pattern_key_file + ".npy")
        else:
            self.pattern_keys = np.load(self.pattern_key_file + ".npy")
            self._logger.info("Loaded file " + self.pattern_key_file + ".npy")
        return self.train_dataloader, self.eval_dataloader, self.test_dataloader

    def get_data_feature(self):
        return {"scaler": self.scaler, "adj_mx": self.adj_mx, "sd_mx": self.sd_mx, "sh_mx": self.sh_mx,
                "ext_dim": self.ext_dim, "num_nodes": self.num_nodes, "feature_dim": self.feature_dim,
                "output_dim": self.output_dim, "num_batches": self.num_batches,
                "dtw_matrix": self.dtw_matrix, "pattern_keys": self.pattern_keys}
