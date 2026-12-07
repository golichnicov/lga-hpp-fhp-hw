from typing import Optional, Tuple
import numpy as np


class HPPModel:
    VELOCITIES = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, 0.0],
        [0.0, -1.0],
    ], dtype=float)

    def __init__(self, height: int, width: int, seed: Optional[int] = None):
        self.height = height
        self.width = width
        self.rng = np.random.default_rng(seed)
        self.grid = np.zeros((4, height, width), dtype=np.uint8)
        self.walls = np.zeros((height, width), dtype=bool)

    def physical_coords(self) -> Tuple[np.ndarray, np.ndarray]:
        r_idx, c_idx = np.indices((self.height, self.width))
        return c_idx.astype(float), r_idx.astype(float)

    def set_channel_walls(self) -> None:
        self.walls[0, :] = True
        self.walls[-1, :] = True
        self.grid[:, self.walls] = 0

    def add_cylinder(self, cy: float, cx: float, radius: float) -> None:
        x_p, y_p = self.physical_coords()
        mask = ((x_p - cx) ** 2 + (y_p - cy) ** 2) <= radius ** 2
        self.walls |= mask
        self.grid[:, self.walls] = 0

    def init_random(self, probs: Tuple[float, float, float, float]) -> None:
        self.grid.fill(0)
        for k, p in enumerate(probs):
            self.grid[k] = (self.rng.random((self.height, self.width)) < p).astype(np.uint8)
        self.grid[:, self.walls] = 0

    def init_disk_pulse(self, cy: float, cx: float, radius: float, p_bg: float, p_disk: float) -> None:
        x_p, y_p = self.physical_coords()
        mask = ((x_p - cx) ** 2 + (y_p - cy) ** 2) <= radius ** 2
        prob_map = np.where(mask, p_disk, p_bg)
        for k in range(4):
            self.grid[k] = (self.rng.random((self.height, self.width)) < prob_map).astype(np.uint8)
        self.grid[:, self.walls] = 0

    def collide(self) -> None:
        n0, n1, n2, n3 = (self.grid[i].astype(np.int8) for i in range(4))
        delta = n0 * n2 * (1 - n1) * (1 - n3) - n1 * n3 * (1 - n0) * (1 - n2)
        self.grid[0] = (n0 - delta).astype(np.uint8)
        self.grid[2] = (n2 - delta).astype(np.uint8)
        self.grid[1] = (n1 + delta).astype(np.uint8)
        self.grid[3] = (n3 + delta).astype(np.uint8)
        if np.any(self.walls):
            self.grid[:, self.walls] = 0

    @staticmethod
    def _stream_array(arr: np.ndarray) -> np.ndarray:
        out = np.zeros_like(arr)
        out[0] = np.roll(arr[0], shift=1, axis=1)
        out[1] = np.roll(arr[1], shift=1, axis=0)
        out[2] = np.roll(arr[2], shift=-1, axis=1)
        out[3] = np.roll(arr[3], shift=-1, axis=0)
        return out

    def stream(self) -> None:
        new_grid = self._stream_array(self.grid)
        if np.any(self.walls):
            hit = new_grid * self.walls[None, :, :]
            new_grid[:, self.walls] = 0
            bounced = hit[[2, 3, 0, 1]]
            new_grid += self._stream_array(bounced)
        self.grid = new_grid

    def step(self) -> None:
        self.collide()
        self.stream()

    def reverse_velocities(self) -> None:
        self.grid = self.grid[[2, 3, 0, 1]].copy()

    @property
    def density(self) -> np.ndarray:
        return np.sum(self.grid, axis=0)

    @property
    def total_mass(self) -> int:
        return int(np.sum(self.grid))

    @property
    def total_momentum(self) -> Tuple[float, float]:
        jx = float(int(np.sum(self.grid[0])) - int(np.sum(self.grid[2])))
        jy = float(int(np.sum(self.grid[1])) - int(np.sum(self.grid[3])))
        return jx, jy

    def coarse_velocity(self, block: int = 8) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        bh = self.height // block
        bw = self.width // block
        g = self.grid[:, :bh * block, :bw * block].astype(float)
        jx = g[0] - g[2]
        jy = g[1] - g[3]
        mass = np.sum(g, axis=0)

        jx_b = jx.reshape(bh, block, bw, block).sum(axis=(1, 3))
        jy_b = jy.reshape(bh, block, bw, block).sum(axis=(1, 3))
        m_b = np.maximum(mass.reshape(bh, block, bw, block).sum(axis=(1, 3)), 1.0)

        x_p, y_p = self.physical_coords()
        xc = x_p[:bh * block, :bw * block].reshape(bh, block, bw, block).mean(axis=(1, 3))
        yc = y_p[:bh * block, :bw * block].reshape(bh, block, bw, block).mean(axis=(1, 3))
        return xc, yc, jx_b / m_b, jy_b / m_b


class FHPModel:
    SQRT3_2 = np.sqrt(3.0) / 2.0
    VELOCITIES = np.array([
        [1.0, 0.0],
        [0.5, SQRT3_2],
        [-0.5, SQRT3_2],
        [-1.0, 0.0],
        [-0.5, -SQRT3_2],
        [0.5, -SQRT3_2],
    ], dtype=float)

    def __init__(self, height: int, width: int, enable_three_body: bool = True, seed: Optional[int] = None):
        if height % 2 != 0:
            raise ValueError("Height must be even for periodic hexagonal grid.")
        self.height = height
        self.width = width
        self.enable_three_body = enable_three_body
        self.rng = np.random.default_rng(seed)
        self.grid = np.zeros((6, height, width), dtype=np.uint8)
        self.walls = np.zeros((height, width), dtype=bool)

    def physical_coords(self) -> Tuple[np.ndarray, np.ndarray]:
        r_idx, c_idx = np.indices((self.height, self.width))
        x_p = c_idx + 0.5 * (r_idx % 2)
        y_p = r_idx * self.SQRT3_2
        return x_p, y_p

    def set_channel_walls(self) -> None:
        self.walls[0, :] = True
        self.walls[-1, :] = True
        self.grid[:, self.walls] = 0

    def add_cylinder(self, cy_phys: float, cx_phys: float, radius: float) -> None:
        x_p, y_p = self.physical_coords()
        mask = ((x_p - cx_phys) ** 2 + (y_p - cy_phys) ** 2) <= radius ** 2
        self.walls |= mask
        self.grid[:, self.walls] = 0

    def init_random(self, probs: Tuple[float, float, float, float, float, float]) -> None:
        self.grid.fill(0)
        for k, p in enumerate(probs):
            self.grid[k] = (self.rng.random((self.height, self.width)) < p).astype(np.uint8)
        self.grid[:, self.walls] = 0

    def init_disk_pulse(self, cy_phys: float, cx_phys: float, radius: float, p_bg: float, p_disk: float) -> None:
        x_p, y_p = self.physical_coords()
        mask = ((x_p - cx_phys) ** 2 + (y_p - cy_phys) ** 2) <= radius ** 2
        prob_map = np.where(mask, p_disk, p_bg)
        for k in range(6):
            self.grid[k] = (self.rng.random((self.height, self.width)) < prob_map).astype(np.uint8)
        self.grid[:, self.walls] = 0

    def collide(self) -> None:
        n = self.grid.astype(np.int8)
        z = 1 - n

        c03 = n[0] * n[3] * z[1] * z[2] * z[4] * z[5]
        c14 = n[1] * n[4] * z[0] * z[2] * z[3] * z[5]
        c25 = n[2] * n[5] * z[0] * z[1] * z[3] * z[4]

        r_bit = self.rng.integers(0, 2, size=(self.height, self.width), dtype=np.int8)
        inv_r = 1 - r_bit

        d03_pos, d03_neg = c03 * r_bit, c03 * inv_r
        d14_pos, d14_neg = c14 * r_bit, c14 * inv_r
        d25_pos, d25_neg = c25 * r_bit, c25 * inv_r

        if self.enable_three_body:
            c024 = n[0] * n[2] * n[4] * z[1] * z[3] * z[5]
            c135 = n[1] * n[3] * n[5] * z[0] * z[2] * z[4]
            delta_3 = c024 - c135
        else:
            delta_3 = 0

        self.grid[0] = (n[0] - c03 + d14_neg + d25_pos - delta_3).astype(np.uint8)
        self.grid[3] = (n[3] - c03 + d14_neg + d25_pos + delta_3).astype(np.uint8)
        self.grid[1] = (n[1] - c14 + d03_pos + d25_neg + delta_3).astype(np.uint8)
        self.grid[4] = (n[4] - c14 + d03_pos + d25_neg - delta_3).astype(np.uint8)
        self.grid[2] = (n[2] - c25 + d03_neg + d14_pos - delta_3).astype(np.uint8)
        self.grid[5] = (n[5] - c25 + d03_neg + d14_pos + delta_3).astype(np.uint8)

        if np.any(self.walls):
            self.grid[:, self.walls] = 0

    @staticmethod
    def _stream_array(arr: np.ndarray) -> np.ndarray:
        out = np.zeros_like(arr)
        out[0] = np.roll(arr[0], shift=1, axis=1)
        out[3] = np.roll(arr[3], shift=-1, axis=1)

        out[1, 1::2, :] = arr[1, 0::2, :]
        out[1, 0::2, :] = np.roll(np.roll(arr[1, 1::2, :], shift=1, axis=0), shift=1, axis=1)

        out[2, 1::2, :] = np.roll(arr[2, 0::2, :], shift=-1, axis=1)
        out[2, 0::2, :] = np.roll(arr[2, 1::2, :], shift=1, axis=0)

        out[4, 0::2, :] = arr[4, 1::2, :]
        out[4, 1::2, :] = np.roll(np.roll(arr[4, 0::2, :], shift=-1, axis=0), shift=-1, axis=1)

        out[5, 0::2, :] = np.roll(arr[5, 1::2, :], shift=1, axis=1)
        out[5, 1::2, :] = np.roll(arr[5, 0::2, :], shift=-1, axis=0)
        return out

    def stream(self) -> None:
        new_grid = self._stream_array(self.grid)
        if np.any(self.walls):
            hit = new_grid * self.walls[None, :, :]
            new_grid[:, self.walls] = 0
            bounced = hit[[3, 4, 5, 0, 1, 2]]
            new_grid += self._stream_array(bounced)
        self.grid = new_grid

    def step(self) -> None:
        self.collide()
        self.stream()

    def reverse_velocities(self) -> None:
        self.grid = self.grid[[3, 4, 5, 0, 1, 2]].copy()

    @property
    def density(self) -> np.ndarray:
        return np.sum(self.grid, axis=0)

    @property
    def total_mass(self) -> int:
        return int(np.sum(self.grid))

    @property
    def total_momentum(self) -> Tuple[float, float]:
        s = np.sum(self.grid, axis=(1, 2)).astype(float)
        jx = float(s[0] + 0.5 * s[1] - 0.5 * s[2] - s[3] - 0.5 * s[4] + 0.5 * s[5])
        jy = float(self.SQRT3_2 * (s[1] + s[2] - s[4] - s[5]))
        return jx, jy

    def even_odd_imbalance(self) -> int:
        n_even = int(np.sum(self.grid[[0, 2, 4]]))
        n_odd = int(np.sum(self.grid[[1, 3, 5]]))
        return n_even - n_odd

    def coarse_velocity(self, block: int = 8) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        bh = self.height // block
        bw = self.width // block
        g = self.grid[:, :bh * block, :bw * block].astype(float)
        jx = g[0] + 0.5 * g[1] - 0.5 * g[2] - g[3] - 0.5 * g[4] + 0.5 * g[5]
        jy = self.SQRT3_2 * (g[1] + g[2] - g[4] - g[5])
        mass = np.sum(g, axis=0)

        jx_b = jx.reshape(bh, block, bw, block).sum(axis=(1, 3))
        jy_b = jy.reshape(bh, block, bw, block).sum(axis=(1, 3))
        m_b = np.maximum(mass.reshape(bh, block, bw, block).sum(axis=(1, 3)), 1.0)

        x_p, y_p = self.physical_coords()
        xc = x_p[:bh * block, :bw * block].reshape(bh, block, bw, block).mean(axis=(1, 3))
        yc = y_p[:bh * block, :bw * block].reshape(bh, block, bw, block).mean(axis=(1, 3))
        return xc, yc, jx_b / m_b, jy_b / m_b