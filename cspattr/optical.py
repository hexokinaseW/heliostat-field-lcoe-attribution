"""M1 光学层: 逐镜效率 (余弦/大气衰减/阴影遮挡/溢出) 与接收器通量图.

公式口径:
- 余弦:  cos_i = sqrt((1 + s_hat·t_hat)/2)
- 大气衰减 (Leary & Hankins):  eta_att = 0.99321 - 1.176e-4 d + 1.97e-8 d^2
- 像斑:  sigma_img = sqrt(sigma_sun^2 + 4 d^2 sigma_tot^2)/cos(eps)
- 溢出: 双 1D 高斯截断独立近似
- 阴影遮挡: 镜面矩形投影重叠, 候选邻居对 KD-tree 预筛 + 全向量化;
  年仿真按 48 个天顶角分箱的太阳状态插值.

性能: annual_eta() 时间分块 (chunk) 控制内存, 布局级缓存由 plant.py 管理.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import erf

SIGMA_SUN_MRAD = 2.79


def _sun_vec(az_deg, el_deg):
    az, el = np.radians(az_deg), np.radians(el_deg)
    return np.stack([np.cos(el) * np.sin(az),
                     np.cos(el) * np.cos(az),
                     np.sin(el)], axis=-1)


class OpticalModel:
    def __init__(self, site, mirror, receiver, atm=None):
        self.site = site
        self.mirror = mirror
        self.receiver = receiver
        self._pairs_cache = {}

    # ------------------------------------------------------------------
    def _pairs(self, xy):
        """布局的候选邻居对 (P,2), 按布局字节缓存."""
        key = hash(xy.tobytes())
        if key not in self._pairs_cache:
            radius = 3.0 * max(self.mirror["w"], self.mirror["h"])
            pairs = cKDTree(xy).query_pairs(radius)
            self._pairs_cache[key] = (
                np.fromiter((i for p in pairs for i in p), dtype=int)
                .reshape(-1, 2) if pairs else np.zeros((0, 2), int))
        return self._pairs_cache[key]

    def _sb_vectorized(self, xy, s_hat):
        """沿太阳方向投影重叠 (全向量化). 返回逐镜 eta_sb."""
        N = len(xy)
        w, h = self.mirror["w"], self.mirror["h"]
        yaw = np.arctan2(-xy[:, 1], -xy[:, 0])
        e_t = np.stack([-np.sin(yaw), np.cos(yaw)], 1)
        e_n = np.stack([np.cos(yaw), np.sin(yaw)], 1)
        pw = w * (np.abs(e_t @ s_hat[:2]) + np.abs(e_n @ s_hat[:2]))
        ph = np.full(N, h * np.abs(s_hat[2]) + h)
        ij = self._pairs(xy)
        shaded = np.zeros(N)
        if len(ij):
            rel = xy[ij[:, 0]] - xy[ij[:, 1]]
            along = rel @ s_hat[:2]
            up = np.where(along > 0, ij[:, 1], ij[:, 0])
            dn = np.where(along > 0, ij[:, 0], ij[:, 1])
            ov = (np.clip(0.5 * (pw[up] + pw[dn]) - np.abs(rel[:, 0]), 0, w)
                  * np.clip(0.5 * (ph[up] + ph[dn]) - np.abs(rel[:, 1]), 0, h))
            np.add.at(shaded, dn, ov)
        return np.clip(1.0 - shaded / (w * h), 0.05, 1.0)

    # ------------------------------------------------------------------
    def _core(self, xy, zen_deg, az_deg, dni, sigma_wind_mrad=0.0,
              reflectivity=None):
        """核心效率计算 (无 S&B). 返回 (eta_main, P_rec, sig_img) 全数组."""
        s = np.atleast_2d(_sun_vec(az_deg, 90.0 - np.asarray(zen_deg)))
        aim = np.array([0.0, 0.0, self.receiver["aim_h"]])
        p = np.column_stack([xy, np.zeros(len(xy))])
        t = aim[None, :] - p
        d = np.linalg.norm(t, axis=1)
        t_hat = t / d[:, None]
        # 手动三分量点积: 本机 BLAS 对 (nt,3)@(3,N) 转置视图有病态慢速
        # (380 ms -> 16 ms, 2026-10-04 实测)
        dot_st = (s[:, 0:1] * t_hat[:, 0] + s[:, 1:2] * t_hat[:, 1]
                  + s[:, 2:3] * t_hat[:, 2])                    # (nt, N)
        eta_cos = np.sqrt(np.clip((1.0 + dot_st) / 2.0, 0.0, 1.0)).T
        eta_att = np.clip(0.99321 - 0.0001176 * d + 1.97e-8 * d ** 2,
                          0.0, 1.0)[:, None] * np.ones_like(eta_cos)
        rho = np.broadcast_to(np.asarray(
            reflectivity if reflectivity is not None
            else self.mirror["refl0"]), eta_cos.shape)
        sig_tot = np.hypot(self.mirror["sigma_slope_mrad"],
                           self.mirror["sigma_track_mrad"])
        sig_tot = float(np.hypot(sig_tot, np.asarray(sigma_wind_mrad)))
        eps = np.arccos(np.clip(dot_st, -1, 1)) / 2.0
        sig_img = (np.sqrt((SIGMA_SUN_MRAD * 1e-3) ** 2
                           + 4.0 * (d * (sig_tot * 1e-3)) ** 2)
                   / np.maximum(np.cos(eps), 0.3))             # (nt, N)
        w_ap = self.receiver.get("w_ap", 2 * np.pi * self.receiver["r_rec"] / 4)
        h_ap = self.receiver["h_rec"]
        eta_spill = (erf(w_ap / (2 * np.sqrt(2) * sig_img))
                     * erf(h_ap / (2 * np.sqrt(2) * sig_img))).T   # (N,nt)
        P = (np.atleast_1d(dni) * self.mirror["w"] * self.mirror["h"])[None, :] \
            * (eta_cos * eta_att * eta_spill) * rho
        return eta_cos * eta_att * eta_spill, P, sig_img.T          # (N,nt)

    # ------------------------------------------------------------------
    def annual_eta(self, xy, zen, az, dni, weights=None,
                   sigma_wind_mrad=0.0, reflectivity=None,
                   sb_bins=48, chunk=1024):
        """DNI 加权年均效率 (标量), 时间分块防内存爆.

        reflectivity 传标量或 None (满反射率基准).
        """
        zen, az, dni = map(np.asarray, (zen, az, dni))
        wts = np.ones_like(dni) if weights is None else weights
        mask = (dni > 1.0) & (zen < 89.0)
        idx = np.where(mask)[0]
        num = den = 0.0
        sb_mean = None
        if sb_bins > 0 and idx.size:
            # S&B 分箱剖面: 每个天顶角箱取箱内中位时刻的太阳向量
            order = np.argsort(zen[idx])
            bins = np.array_split(idx[order], sb_bins)
            sb_prof = np.ones(idx.size)
            for b in bins:
                if b.size == 0:
                    continue
                m = b[b.size // 2]
                s_hat = _sun_vec(az[m], 90.0 - zen[m])
                sb_prof[np.isin(idx, b)] = self._sb_vectorized(xy, s_hat).mean()
            sb_mean_full = np.ones_like(dni)
            sb_mean_full[idx] = sb_prof
            sb_mean = sb_mean_full
        for i0 in range(0, idx.size, chunk):
            c = idx[i0:i0 + chunk]
            eta, _, _ = self._core(xy, zen[c], az[c], dni[c],
                                   sigma_wind_mrad, reflectivity)
            eta_t = eta.mean(axis=0)
            if sb_mean is not None:
                eta_t = eta_t * sb_mean[c]
            num += float((eta_t * dni[c] * wts[c]).sum())
            den += float((dni[c] * wts[c]).sum())
        return num / max(den, 1e-9)

    # ------------------------------------------------------------------
    def efficiency(self, xy, zen_deg, az_deg, dni, sigma_wind_mrad=0.0,
                   reflectivity=None):
        """单时刻/少时刻效率 (含 S&B), 供设计点与通量图使用."""
        eta, P, _ = self._core(xy, zen_deg, az_deg, dni,
                               sigma_wind_mrad, reflectivity)
        s0 = _sun_vec(np.atleast_1d(az_deg)[0], 90.0 - np.atleast_1d(zen_deg)[0])[0]
        eta_sb = self._sb_vectorized(xy, s0)
        P = P * eta_sb[:, None]
        return {"eta_cos": None, "eta_att": None, "eta_sb": eta_sb,
                "eta_spill": None, "P_rec": P, "slant_range":
                np.linalg.norm(xy, axis=1)}

    def annual_eta_pair(self, xy, zen, az, dni, weights=None,
                        sigma_wind_mrad=0.0, reflectivity=None,
                        sb_bins=24, chunk=1024):
        """单次核计算同时返回 (base_eta, sb_eta): 无 S&B 与含 S&B 的 DNI 加权
        年均效率. 与 annual_eta 两次调用等效但核只算一遍 (2026-10-04 提速)."""
        zen, az, dni = map(np.asarray, (zen, az, dni))
        wts = np.ones_like(dni) if weights is None else weights
        mask = (dni > 1.0) & (zen < 89.0)
        idx = np.where(mask)[0]
        sb_mean_full = np.ones_like(dni)
        if sb_bins > 0 and idx.size:
            order = np.argsort(zen[idx])
            bins = np.array_split(idx[order], sb_bins)
            sb_prof = np.ones(idx.size)
            for b in bins:
                if b.size == 0:
                    continue
                m = b[b.size // 2]
                s_hat = _sun_vec(az[m], 90.0 - zen[m])
                sb_prof[np.isin(idx, b)] = self._sb_vectorized(xy, s_hat).mean()
            sb_mean_full[idx] = sb_prof
        num_b = num_s = den = 0.0
        for i0 in range(0, idx.size, chunk):
            c = idx[i0:i0 + chunk]
            eta, _, _ = self._core(xy, zen[c], az[c], dni[c],
                                   sigma_wind_mrad, reflectivity)
            eta_t = eta.mean(axis=0)
            w = dni[c] * wts[c]
            num_b += float((eta_t * w).sum())
            num_s += float((eta_t * sb_mean_full[c] * w).sum())
            den += float(w.sum())
        den = max(den, 1e-9)
        return num_b / den, num_s / den

    # ------------------------------------------------------------------
    def flux_map(self, xy, zen_deg, az_deg, dni, ntheta=48, nz=60,
                 sigma_wind_mrad=0.0, reflectivity=None, aim_rings=(0.5,)):
        """接收器 (theta, z) 通量图 W/m2, 分块向量化."""
        res = self.efficiency(xy, zen_deg, az_deg, dni,
                              sigma_wind_mrad, reflectivity)
        sig_tot = float(np.hypot(np.hypot(self.mirror["sigma_slope_mrad"],
                                          self.mirror["sigma_track_mrad"]),
                                 np.asarray(sigma_wind_mrad))) * 1e-3
        d = np.linalg.norm(np.column_stack(
            [xy, np.zeros(len(xy))]) - np.array([0, 0, self.receiver["aim_h"]]),
            axis=1)
        sig_img = np.sqrt((SIGMA_SUN_MRAD * 1e-3) ** 2
                          + 4.0 * (d * sig_tot) ** 2)
        r_rec, h_rec = self.receiver["r_rec"], self.receiver["h_rec"]
        th = np.linspace(0, 2 * np.pi, ntheta + 1)
        z = np.linspace(0, h_rec, nz + 1)
        Th = (th[:-1] + np.diff(th) / 2)[:, None]
        Z = (z[:-1] + np.diff(z) / 2)[None, :]
        th_k = np.arctan2(xy[:, 1], xy[:, 0]) % (2 * np.pi)
        P = res["P_rec"].ravel()
        F = np.zeros((ntheta, nz))
        for z_k in np.array(aim_rings) * h_rec:
            dzi = Z - z_k                               # (1,nz)
            for i0 in range(0, len(xy), 256):
                i1 = min(i0 + 256, len(xy))
                dth = np.abs(Th - th_k[i0:i1][:, None, None])   # (n,nt,1)
                dth = np.minimum(dth, 2 * np.pi - dth) * r_rec
                g = np.exp(-(dth ** 2 + dzi ** 2)
                           / (2 * sig_img[i0:i1][:, None, None] ** 2))
                F += (P[i0:i1][:, None, None] * g
                      / (2 * np.pi * sig_img[i0:i1][:, None, None] ** 2)
                      ).sum(axis=0) / len(aim_rings)
        return F, th, z
