import numpy as np
from sklearn.utils import shuffle


class RadarSignalGenerator:
    def __init__(self, n_samples_per_class=200, random_state=42):
        self.n_samples_per_class = n_samples_per_class
        self.random_state = random_state
        self.radar_types = ['搜索雷达', '跟踪雷达', '成像雷达', '火控雷达', '预警雷达']
        self.mod_types = ['CW', 'LFM', 'BPSK', 'NOISEFM']
        self.n_platforms = 3
        self.platform_base_doa = np.array([55.0, 135.0, 235.0], dtype=float)
        self.platform_rf_offset = np.array([-0.35, 0.0, 0.35], dtype=float)

        self._rf_center_ghz = np.array([3.2, 9.5, 8.0, 10.5, 1.5], dtype=float)
        self._rf_std_ghz = np.array([0.18, 0.20, 0.35, 0.25, 0.12], dtype=float)

        self._pa_mean = np.array([42.0, 78.0, 92.0, 62.0, 30.0], dtype=float)
        self._pa_std = np.array([5.5, 6.0, 4.0, 6.5, 5.0], dtype=float)

        self._pw_mean_us = np.array([5.0, 2.0, 42.0, 10.0, 25.0], dtype=float)
        self._pw_std_us = np.array([1.2, 0.6, 6.0, 2.0, 4.5], dtype=float)

        self._pri_mean_us = np.array([1200.0, 520.0, 1600.0, 820.0, 4200.0], dtype=float)
        self._pri_jitter = np.array([0.12, 0.06, 0.25, 0.08, 0.10], dtype=float)

        self._scan_amp_deg = np.array([70.0, 6.0, 25.0, 10.0, 90.0], dtype=float)
        self._doa_jitter_deg = np.array([6.0, 2.2, 8.5, 3.5, 7.0], dtype=float)

        self._scan_period_mean_ms = np.array([2200.0, 450.0, 1200.0, 650.0, 6500.0], dtype=float)
        self._scan_period_std_ms = np.array([280.0, 80.0, 180.0, 90.0, 700.0], dtype=float)

        self._mod_probs = np.array(
            [
                [0.10, 0.55, 0.30, 0.05],
                [0.60, 0.10, 0.25, 0.05],
                [0.05, 0.20, 0.10, 0.65],
                [0.45, 0.35, 0.15, 0.05],
                [0.10, 0.55, 0.30, 0.05],
            ],
            dtype=float,
        )

        self._bw_mean_mhz_by_mod = np.array([3.0, 18.0, 8.0, 120.0], dtype=float)
        self._bw_std_mhz_by_mod = np.array([1.2, 5.0, 2.5, 35.0], dtype=float)

    def _wrap_doa(self, doa_deg):
        doa = np.mod(doa_deg, 360.0)
        doa = np.where(doa < 0.0, doa + 360.0, doa)
        return doa

    def _one_hot(self, codes, n_classes):
        oh = np.zeros((len(codes), n_classes), dtype=float)
        oh[np.arange(len(codes)), codes.astype(int)] = 1.0
        return oh

    def _generate_type_platform(self, rng, type_idx, platform_id, n, start_time_us):
        base_doa = float(self.platform_base_doa[int(platform_id)] + rng.normal(0.0, 10.0))
        rf = rng.normal(
            loc=float(self._rf_center_ghz[type_idx] + self.platform_rf_offset[int(platform_id)]),
            scale=float(self._rf_std_ghz[type_idx]),
            size=n,
        )
        rf = np.clip(rf, 0.6, 18.0)

        pri_mean = float(self._pri_mean_us[type_idx])
        pri_jit = float(self._pri_jitter[type_idx])
        if type_idx in {0, 4}:
            alt = pri_mean * float(rng.uniform(0.82, 1.18))
            pri_base = np.where(np.arange(n) % 2 == 0, pri_mean, alt)
            pri = pri_base * rng.normal(1.0, pri_jit, size=n)
        elif type_idx == 2:
            pri = rng.uniform(220.0, 2600.0, size=n) * rng.normal(1.0, pri_jit, size=n)
        else:
            pri = pri_mean * rng.normal(1.0, pri_jit, size=n)
        pri = np.clip(pri, 120.0, 8000.0)

        toa = float(start_time_us) + np.cumsum(pri)

        scan_period = rng.normal(
            loc=float(self._scan_period_mean_ms[type_idx]),
            scale=float(self._scan_period_std_ms[type_idx]),
        )
        scan_period = float(np.clip(scan_period, 200.0, 9000.0))
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        scan_amp = float(self._scan_amp_deg[type_idx])
        doa_jit = float(self._doa_jitter_deg[type_idx])
        toa_ms = toa / 1000.0
        doa = (
            base_doa
            + scan_amp * np.sin((2.0 * np.pi * (toa_ms / scan_period)) + phase)
            + rng.normal(0.0, doa_jit, size=n)
        )
        doa = self._wrap_doa(doa)

        pw = rng.normal(
            loc=float(self._pw_mean_us[type_idx]),
            scale=float(self._pw_std_us[type_idx]),
            size=n,
        )
        pw = np.clip(pw, 0.15, 70.0)
        pw = np.minimum(pw, pri * 0.85)

        pa = rng.normal(
            loc=float(self._pa_mean[type_idx]),
            scale=float(self._pa_std[type_idx]),
            size=n,
        )
        pa = np.clip(pa, 0.0, 120.0)

        mod_probs = self._mod_probs[type_idx]
        mod_code = rng.choice(len(self.mod_types), size=n, p=mod_probs)
        mod_oh = self._one_hot(mod_code, len(self.mod_types))

        bw = rng.normal(
            loc=self._bw_mean_mhz_by_mod[mod_code],
            scale=self._bw_std_mhz_by_mod[mod_code],
            size=n,
        )
        bw = np.clip(bw, 0.8, 260.0)

        snr = 25.0 + 0.28 * (pa - 50.0) - 0.04 * (bw - 15.0) + rng.normal(0.0, 3.0, size=n)
        snr = np.clip(snr, 0.0, 45.0)

        scan_feat = scan_period + rng.normal(0.0, scan_period * 0.01, size=n)
        scan_feat = np.clip(scan_feat, 150.0, 9500.0)

        features = np.column_stack([pa, pw, doa, rf, pri, toa, bw, scan_feat, snr, mod_oh])
        return features

    def generate(self, noise_level=0.1, loss_rate=0.1, interleaving_rate=0.2):
        """
        Generate radar data with specified conditions.
        noise_level: Ratio of noise points to add (relative to signal count).
        loss_rate: Ratio of signal points to drop.
        interleaving_rate: Ratio of signal points to corrupt (simulate overlap/interleaving).
        """
        rng = np.random.default_rng(self.random_state)

        platform_ref = rng.uniform(0.0, 2.0e5, size=self.n_platforms)
        platform_start_by_type = np.zeros((len(self.radar_types), self.n_platforms), dtype=float)
        for p in range(self.n_platforms):
            s0 = float(platform_ref[p])
            s_track = s0 + float(rng.uniform(3.0e5, 6.0e5))
            s_fc = s_track + float(rng.uniform(5.0e4, 1.2e5))
            s_jam = s0 + float(rng.uniform(0.0, 7.0e5))
            s_ew = s0 + float(rng.uniform(0.0, 1.0e5))
            platform_start_by_type[0, p] = s0
            platform_start_by_type[1, p] = s_track
            platform_start_by_type[2, p] = s_jam
            platform_start_by_type[3, p] = s_fc
            platform_start_by_type[4, p] = s_ew

        counts = np.full((len(self.radar_types), self.n_platforms), self.n_samples_per_class // self.n_platforms, dtype=int)
        remainder = self.n_samples_per_class - int(counts.sum(axis=1)[0])
        if remainder > 0:
            counts[:, 0] += remainder

        X_list = []
        y_list = []
        for type_idx in range(len(self.radar_types)):
            for p in range(self.n_platforms):
                n = int(counts[type_idx, p])
                if n <= 0:
                    continue
                start = platform_start_by_type[type_idx, p]
                feats = self._generate_type_platform(rng, type_idx, p, n, start)
                labels = np.full(n, type_idx, dtype=int)
                X_list.append(feats)
                y_list.append(labels)

        X = np.vstack(X_list)
        y = np.concatenate(y_list)

        if loss_rate > 0.0:
            keep_mask = np.ones(len(y), dtype=bool)
            for cls in range(len(self.radar_types)):
                idx = np.where(y == cls)[0]
                if idx.size == 0:
                    continue
                n_keep = int(np.round(idx.size * (1.0 - loss_rate)))
                n_keep = int(np.clip(n_keep, 0, idx.size))
                if n_keep < idx.size:
                    keep_idx = rng.choice(idx, size=n_keep, replace=False)
                    drop_mask = np.ones(idx.size, dtype=bool)
                    keep_pos = np.isin(idx, keep_idx)
                    drop_mask = ~keep_pos
                    keep_mask[idx[drop_mask]] = False
            X = X[keep_mask]
            y = y[keep_mask]

        if interleaving_rate > 0.0:
            signal_idx = np.where(y != -1)[0]
            n_interleave = int(np.round(signal_idx.size * float(interleaving_rate)))
            n_interleave = int(np.clip(n_interleave, 0, signal_idx.size))
            if n_interleave > 0:
                target_idx = rng.choice(signal_idx, size=n_interleave, replace=False)
                donor_idx = rng.choice(signal_idx, size=n_interleave, replace=True)
                for i in range(n_interleave):
                    if y[donor_idx[i]] == y[target_idx[i]]:
                        alt = signal_idx[signal_idx != donor_idx[i]]
                        if alt.size > 0:
                            donor_idx[i] = int(rng.choice(alt, size=1)[0])

                lam = rng.uniform(0.25, 0.70, size=n_interleave)
                core_slice = slice(3, 9)
                X[target_idx, core_slice] = (
                    lam[:, None] * X[target_idx, core_slice]
                    + (1.0 - lam)[:, None] * X[donor_idx, core_slice]
                    + rng.normal(0.0, 0.35, size=(n_interleave, 6))
                )
                X[target_idx, 2] = self._wrap_doa(X[target_idx, 2] + rng.normal(0.0, 18.0, size=n_interleave))
                X[target_idx, 0] = np.clip(X[target_idx, 0] + rng.normal(0.0, 8.0, size=n_interleave), 0.0, 120.0)
                X[target_idx, 1] = np.clip(X[target_idx, 1] + rng.normal(0.0, 2.5, size=n_interleave), 0.15, 70.0)
                X[target_idx, 4] = np.clip(X[target_idx, 4], 120.0, 8000.0)
                X[target_idx, 1] = np.minimum(X[target_idx, 1], X[target_idx, 4] * 0.85)

                mod_slice = slice(9, 9 + len(self.mod_types))
                swap_mask = rng.random(n_interleave) < 0.65
                if np.any(swap_mask):
                    X[target_idx[swap_mask], mod_slice] = X[donor_idx[swap_mask], mod_slice]
                X[target_idx, 6] = np.clip(X[target_idx, 6], 0.8, 260.0)
                X[target_idx, 7] = np.clip(X[target_idx, 7], 150.0, 9500.0)
                X[target_idx, 8] = np.clip(X[target_idx, 8], 0.0, 45.0)

        n_noise = int(np.round(len(X) * float(noise_level)))
        if n_noise > 0:
            pa_n = rng.uniform(0.0, 120.0, size=n_noise)
            doa_n = rng.uniform(0.0, 360.0, size=n_noise)
            rf_n = rng.uniform(0.6, 18.0, size=n_noise)
            pri_n = rng.uniform(120.0, 8000.0, size=n_noise)
            pw_n = rng.uniform(0.15, 70.0, size=n_noise)
            pw_n = np.minimum(pw_n, pri_n * 0.85)
            toa_n = rng.uniform(0.0, 6.0e6, size=n_noise)
            bw_n = rng.uniform(0.8, 260.0, size=n_noise)
            scan_n = rng.uniform(150.0, 9500.0, size=n_noise)
            snr_n = rng.uniform(0.0, 45.0, size=n_noise)
            mod_code_n = rng.integers(0, len(self.mod_types), size=n_noise)
            mod_oh_n = self._one_hot(mod_code_n, len(self.mod_types))
            noise_points = np.column_stack([pa_n, pw_n, doa_n, rf_n, pri_n, toa_n, bw_n, scan_n, snr_n, mod_oh_n])
            noise_labels = np.full(n_noise, -1, dtype=int)

            X = np.vstack([X, noise_points])
            y = np.concatenate([y, noise_labels])

        X, y = shuffle(X, y, random_state=self.random_state)
        return X, y

if __name__ == "__main__":
    gen = RadarSignalGenerator()
    X, y = gen.generate(noise_level=0.1)
    print(f"Generated shape: {X.shape}")
    print(f"Labels: {np.unique(y)}")
