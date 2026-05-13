import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation, PillowWriter
import warnings
from matplotlib.tri import Triangulation
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================================
# 期望系统的数值模拟
# ============================================================================

class DesiredSystemSimulator:
    """
    期望系统仿真器
    使用一阶积分器模拟：dx/dt = u_d(x)
    
    期望速度场：
    u_dx = 1
    u_dy = 0.05 * atan(x - x_0) * exp(-(x - x_0)^2 / 100) * y
    u_dz = 0.05 * atan(x - x_0) * exp(-(x - x_0)^2 / 100) * z
    """
    
    def __init__(self):
        # 系统参数
        self.n_per_side = 8  # 每边8个无人机
        self.n_total = self.n_per_side ** 3  # 总共512个
        
        # 窗口参数
        self.x0 = 0.0  # 窗口位置
        self.window_width = 5.0  # 窗口宽度
        self.window_height = 5.0  # 窗口高度
        
        # 仿真参数
        self.dt = 0.001  # 时间步长（欧拉法）
        self.t_start = 0.0
        self.t_end = 50.0  # 总仿真时间
        
        # 初始化参数
        self.initial_spacing = 1.0  # 初始立方体间距
        self.initial_x = -25.0  # 初始x位置
        
        # 存储
        self.positions = None
        self.time_history = []
        self.position_history = []
        
        # 初始化系统
        self._initialize_positions()
    
    def _initialize_positions(self):
        """初始化8×8×8立方体编队"""
        # 创建立方体网格
        grid_1d = np.linspace(0, 
                              (self.n_per_side - 1) * self.initial_spacing,
                              self.n_per_side)
        grid_1d -= grid_1d.mean()  # 中心化
        
        x, y, z = np.meshgrid(grid_1d, grid_1d, grid_1d, indexing='ij')
        
        # 设置初始位置
        self.positions = np.stack([
            x.ravel() + self.initial_x,  # x坐标
            y.ravel(),                    # y坐标
            z.ravel()                     # z坐标
        ], axis=-1)
        
        print(f"初始化完成：{self.n_total}个无人机")
        print(f"初始立方体中心: ({self.initial_x:.1f}, 0, 0)")
        print(f"立方体边长: {(self.n_per_side - 1) * self.initial_spacing:.1f}")
    
    def desired_velocity(self, positions):
        """
        计算期望速度场 u_d(x, y, z)
        
        u_dx = 1
        u_dy = 0.05 * atan(x - x_0) * exp(-(x - x_0)^2 / 100) * y
        u_dz = 0.05 * atan(x - x_0) * exp(-(x - x_0)^2 / 100) * z
        """
        x = positions[:, 0]
        y = positions[:, 1]
        z = positions[:, 2]
        
        # x方向：恒定速度
        u_dx = np.ones_like(x)
        
        # 计算收缩/扩张因子
        x_rel = x - self.x0  # 相对于窗口的x位置
        
        # atan项：控制收缩和扩张的方向
        # x < x0时，atan < 0，向内收缩
        # x > x0时，atan > 0，向外扩张
        atan_term = np.arctan(x_rel)
        
        # exp项：控制作用范围（高斯型衰减）
        exp_term = np.exp(-(x_rel**2) / 100.0)
        
        # 组合因子
        factor = 0.05 * atan_term * exp_term
        
        # y和z方向：收缩/扩张速度
        u_dy = factor * y
        u_dz = factor * z
        
        velocities = np.stack([u_dx, u_dy, u_dz], axis=-1)
        return velocities
    
    def calculate_all_Gi_given_positions(self, positions):
        """
        给定位置，计算所有智能体的 G_i 矩阵。外部接口。
        
        Args:
            positions (np.ndarray): (512, 3) 形状的智能体位置数组。
        
        Returns:
            G_all (np.ndarray): (512, 3, 3) 形状的 G_i 矩阵数组。
        """
        n = self.n_per_side
        
        # 1. 将 (512, 3) 的位置重塑为 (8, 8, 8, 3) 的晶格
        pos_grid = positions.reshape(n, n, n, 3)
        
        # 2. 创建一个 (10, 10, 10, 3) 的填充网格，用于存放幽灵智能体
        pos_padded = np.zeros((n + 2, n + 2, n + 2, 3))
        
        # 2a. 将真实位置复制到中心
        pos_padded[1:-1, 1:-1, 1:-1] = pos_grid
        
        # 2b. 根据 Proposition 3 计算幽灵智能体位置
        pos_padded[0, 1:-1, 1:-1] = 3 * pos_grid[0, :, :] - 2 * pos_grid[1, :, :]  
        pos_padded[n+1, 1:-1, 1:-1] = 3 * pos_grid[n-1, :, :] - 2 * pos_grid[n-2, :, :] 
        pos_padded[1:-1, 0, 1:-1] = 3 * pos_grid[:, 0, :] - 2 * pos_grid[:, 1, :]  
        pos_padded[1:-1, n+1, 1:-1] = 3 * pos_grid[:, n-1, :] - 2 * pos_grid[:, n-2, :] 
        pos_padded[1:-1, 1:-1, 0] = 3 * pos_grid[:, :, 0] - 2 * pos_grid[:, :, 1]  
        pos_padded[1:-1, 1:-1, n+1] = 3 * pos_grid[:, :, n-1] - 2 * pos_grid[:, :, n-2] 
        
        # 3. 矢量化计算 G_i 的所有列
        col_0 = (pos_padded[2:, 1:-1, 1:-1] - pos_padded[:-2, 1:-1, 1:-1]) / 2.0
        col_1 = (pos_padded[1:-1, 2:, 1:-1] - pos_padded[1:-1, :-2, 1:-1]) / 2.0
        col_2 = (pos_padded[1:-1, 1:-1, 2:] - pos_padded[1:-1, 1:-1, :-2]) / 2.0
        G_all = np.stack([col_0, col_1, col_2], axis=-1)
        return G_all.reshape(self.n_total, 3, 3)

    def calculate_all_det_Gi_given_positions(self, positions):
        """
        给定位置，计算所有智能体的 G_i 矩阵的行列式。外部接口。

        Args:
            positions (np.ndarray): (512, 3) 形状的智能体位置数组。
        
        Returns:
            det_G_all (np.ndarray): (512,) 形状的 G_i 矩阵行列式数组。
        """
        G_all = self.calculate_all_Gi_given_positions(positions)
        return np.linalg.det(G_all)

    def calculate_i_density_given_positions(self, positions):
        """
        给定位置，计算所有智能体的密度 ρ_i = 1 / det(G_i)。外部接口。

        Args:
            positions (np.ndarray): (512, 3) 形状的智能体位置数组。
        
        Returns:
            density_all (np.ndarray): (512,) 形状的密度数组。
        """
        det_G_all = self.calculate_all_det_Gi_given_positions(positions)
        density_all = 1.0 / det_G_all
        return density_all

    def calculate_all_Gi_inverse_given_positions(self, positions):
        """
        给定位置，计算所有智能体的 G_i 矩阵的逆矩阵。外部接口。

        Args:
            positions (np.ndarray): (512, 3) 形状的智能体位置数组。
        
        Returns:
            G_inv_all (np.ndarray): (512, 3, 3) 形状的 G_i 矩阵逆矩阵数组。
        """
        G_all = self.calculate_all_Gi_given_positions(positions)
        G_inv_all = np.linalg.inv(G_all)
        return G_inv_all

    def euler_step(self):
        """欧拉法更新一步"""
        # 计算当前速度
        velocities = self.desired_velocity(self.positions)
        
        # 欧拉更新：x(t+dt) = x(t) + dt * u_d(x(t))
        self.positions = self.positions + self.dt * velocities
    
    def simulate(self):
        """运行完整仿真"""
        print("" + "="*70)
        print("开始仿真期望系统")
        print("="*70)
        
        current_time = self.t_start
        step = 0
        save_interval = 10  # 每10步保存一次
        
        while current_time <= self.t_end:
            # 保存历史
            if step % save_interval == 0:
                self.time_history.append(current_time)
                self.position_history.append(self.positions.copy())
                
                # 打印进度
                if step % 500 == 0:
                    progress = 100 * current_time / self.t_end
                    mean_x = self.positions[:, 0].mean()
                    std_y = self.positions[:, 1].std()
                    std_z = self.positions[:, 2].std()
                    print(f"t={current_time:6.2f}s ({progress:5.1f}%) | "
                          f"x_mean={mean_x:6.2f} | "
                          f"y_std={std_y:5.2f} | "
                          f"z_std={std_z:5.2f}")
            
            # 欧拉法更新
            self.euler_step()
            current_time += self.dt
            step += 1
        
        print(f"仿真完成！总步数: {step}")
        print(f"保存快照数: {len(self.time_history)}")


    def analyze_Gi_determinant_distribution(self):
        """分析位置时间序列中 G_i 矩阵行列式的分布情况
        输出每一时刻各个位置的det(Gi)矩阵、每一时刻的det(Gi)统计量（均值、最小值、最大值）。
        """
        if not self.position_history:
            print("尚未运行仿真，无法分析 G_i 行列式。")
            return None

        positions_array = np.array(self.position_history)               # (T, N, 3)
        num_snapshots = positions_array.shape[0]
        det_G_time_series = np.empty((num_snapshots, self.n_total))     # (T, N)

        for idx, pos in enumerate(positions_array):
            det_G_time_series[idx] = self.calculate_all_det_Gi_given_positions(pos)

        print("\n" + "="*70)
        print("G_i 矩阵行列式分布分析")
        print("="*70)

        print("-"*70)
        print(f"全局均值: {det_G_time_series.mean():.4f}")
        print(f"全局最小值: {det_G_time_series.min():.4f}")
        print(f"全局最大值: {det_G_time_series.max():.4f}")
        return det_G_time_series
    
    def analyze_formation(self):
        """分析编队形状随时间的变化"""
        times = np.array(self.time_history)
        positions_array = np.array(self.position_history)
        
        # 计算各个时刻的统计量
        mean_x = positions_array[:, :, 0].mean(axis=1)
        std_y = positions_array[:, :, 1].std(axis=1)
        std_z = positions_array[:, :, 2].std(axis=1)
        
        # 找到关键时刻
        idx_before = np.argmin(np.abs(mean_x - (self.x0 - 10)))
        idx_at = np.argmin(np.abs(mean_x - self.x0))
        idx_after = np.argmin(np.abs(mean_x - (self.x0 + 10)))
        
        print("\n" + "="*70)
        print("编队形状分析")
        print("="*70)
        print(f"\n窗口前10m (t={times[idx_before]:.2f}s):")
        print(f"  Y方向标准差: {std_y[idx_before]:.3f}")
        print(f"  Z方向标准差: {std_z[idx_before]:.3f}")
        
        print(f"窗口处 (t={times[idx_at]:.2f}s):")
        print(f"  Y方向标准差: {std_y[idx_at]:.3f} (压缩率: {(1-std_y[idx_at]/std_y[0])*100:.1f}%)")
        print(f"  Z方向标准差: {std_z[idx_at]:.3f} (压缩率: {(1-std_z[idx_at]/std_z[0])*100:.1f}%)")
        
        print(f"窗口后10m (t={times[idx_after]:.2f}s):")
        print(f"  Y方向标准差: {std_y[idx_after]:.3f} (恢复率: {std_y[idx_after]/std_y[0]*100:.1f}%)")
        print(f"  Z方向标准差: {std_z[idx_after]:.3f} (恢复率: {std_z[idx_after]/std_z[0]*100:.1f}%)")
        
        return times, mean_x, std_y, std_z

# ============================================================================
# 可视化工具
# ============================================================================

class Visualizer:
    """可视化工具类"""
    
    def __init__(self, simulator):
        self.simulator = simulator
        self.fig = None
        self.axes = None
    
    def plot_velocity_field(self):
        """绘制期望速度场的特性"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 创建测试网格
        x = np.linspace(-30, 20, 100)
        y_test = 5.0  # 测试y值
        z_test = 5.0  # 测试z值
        
        # 计算速度场分量
        positions_y = np.stack([x, y_test * np.ones_like(x), np.zeros_like(x)], axis=-1)
        positions_z = np.stack([x, np.zeros_like(x), z_test * np.ones_like(x)], axis=-1)
        
        vel_y = self.simulator.desired_velocity(positions_y)
        vel_z = self.simulator.desired_velocity(positions_z)
        
        # 1. u_dy vs x
        axes[0, 0].plot(x, vel_y[:, 1], 'b-', linewidth=2)
        axes[0, 0].axvline(x=self.simulator.x0, color='r', linestyle='--', label='窗口位置')
        axes[0, 0].axhline(y=0, color='k', linestyle='-', alpha=0.3)
        axes[0, 0].set_xlabel('x', fontsize=12)
        axes[0, 0].set_ylabel(f'$u_{{dy}}$ (y={y_test})', fontsize=12)
        axes[0, 0].set_title('Y方向速度分量', fontsize=13, fontweight='bold')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].legend()
        
        # 2. u_dz vs x
        axes[0, 1].plot(x, vel_z[:, 2], 'g-', linewidth=2)
        axes[0, 1].axvline(x=self.simulator.x0, color='r', linestyle='--', label='窗口位置')
        axes[0, 1].axhline(y=0, color='k', linestyle='-', alpha=0.3)
        axes[0, 1].set_xlabel('x', fontsize=12)
        axes[0, 1].set_ylabel(f'$u_{{dz}}$ (z={z_test})', fontsize=12)
        axes[0, 1].set_title('Z方向速度分量', fontsize=13, fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].legend()
        
        # 3. 速度场矢量图（XY平面）
        x_grid = np.linspace(-30, 20, 20)
        y_grid = np.linspace(-10, 10, 15)
        X, Y = np.meshgrid(x_grid, y_grid)
        positions_grid = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], axis=-1)
        vel_grid = self.simulator.desired_velocity(positions_grid)
        U = vel_grid[:, 0].reshape(X.shape)
        V = vel_grid[:, 1].reshape(Y.shape)
        
        axes[1, 0].quiver(X, Y, U, V, alpha=0.6)
        axes[1, 0].axvline(x=self.simulator.x0, color='r', linestyle='--', linewidth=2)
        axes[1, 0].add_patch(plt.Rectangle((self.simulator.x0 - 0.5, -self.simulator.window_width/2),
                                          1, self.simulator.window_width,
                                          fill=False, color='r', linewidth=2))
        axes[1, 0].set_xlabel('x', fontsize=12)
        axes[1, 0].set_ylabel('y', fontsize=12)
        axes[1, 0].set_title('速度场矢量图（XY平面）', fontsize=13, fontweight='bold')
        axes[1, 0].set_aspect('equal')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. 收缩/扩张因子
        x_rel = x - self.simulator.x0
        atan_term = np.arctan(x_rel)
        exp_term = np.exp(-(x_rel**2) / 100.0)
        factor = 0.05 * atan_term * exp_term
        
        axes[1, 1].plot(x, factor, 'purple', linewidth=2, label='收缩/扩张因子')
        axes[1, 1].axvline(x=self.simulator.x0, color='r', linestyle='--', label='窗口位置')
        axes[1, 1].axhline(y=0, color='k', linestyle='-', alpha=0.3)
        axes[1, 1].fill_between(x, 0, factor, where=(factor < 0), alpha=0.3, color='blue', label='收缩区')
        axes[1, 1].fill_between(x, 0, factor, where=(factor > 0), alpha=0.3, color='red', label='扩张区')
        axes[1, 1].set_xlabel('x', fontsize=12)
        axes[1, 1].set_ylabel('因子值', fontsize=12)
        axes[1, 1].set_title('收缩/扩张因子 = 0.05 × atan(x-x₀) × exp(-(x-x₀)²/100)', fontsize=11, fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].legend()
        
        plt.tight_layout()
        plt.savefig('velocity_field_analysis.png', dpi=150, bbox_inches='tight')
        print("速度场分析图已保存: velocity_field_analysis.png")
        plt.show()
    
    def plot_formation_evolution(self):
        """绘制编队形状随时间的演化"""
        times, mean_x, std_y, std_z = self.simulator.analyze_formation()
        
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        
        # 1. 编队中心位置
        axes[0].plot(times, mean_x, 'b-', linewidth=2, label='编队中心x坐标')
        axes[0].axhline(y=self.simulator.x0, color='r', linestyle='--', linewidth=2, label='窗口位置')
        axes[0].set_xlabel('时间 (s)', fontsize=12)
        axes[0].set_ylabel('x坐标 (m)', fontsize=12)
        axes[0].set_title('编队中心位置演化', fontsize=13, fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()
        
        # 2. 编队尺寸（Y和Z方向标准差）
        axes[1].plot(times, std_y, 'g-', linewidth=2, label='Y方向标准差')
        axes[1].plot(times, std_z, 'm-', linewidth=2, label='Z方向标准差')
        axes[1].axvline(x=times[np.argmin(np.abs(mean_x - self.simulator.x0))], 
                       color='r', linestyle='--', linewidth=2, label='通过窗口时刻')
        axes[1].set_xlabel('时间 (s)', fontsize=12)
        axes[1].set_ylabel('标准差 (m)', fontsize=12)
        axes[1].set_title('编队尺寸演化（收缩-恢复过程）', fontsize=13, fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()
        
        plt.tight_layout()
        plt.savefig('formation_evolution.png', dpi=150, bbox_inches='tight')
        print("编队演化图已保存: formation_evolution.png")
        plt.show()
    
    def plot_snapshots_3d(self, snapshot_times=[0, 5, 10, 20, 30, 45]):
        """绘制关键时刻的3D快照"""
        times = np.array(self.simulator.time_history)
        positions = self.simulator.position_history
        
        # 找到最接近指定时间的索引
        snapshot_indices = []
        actual_times = []
        for t in snapshot_times:
            idx = np.argmin(np.abs(times - t))
            snapshot_indices.append(idx)
            actual_times.append(times[idx])
        
        # 创建子图
        n_snapshots = len(snapshot_indices)
        fig = plt.figure(figsize=(15, 10))
        fig.suptitle('无人机群穿越窗口过程（期望系统）', fontsize=16, fontweight='bold')
        
        for i, (idx, t) in enumerate(zip(snapshot_indices, actual_times)):
            ax = fig.add_subplot(2, 3, i + 1, projection='3d')
            
            pos = positions[idx]
            
            # 绘制无人机
            ax.scatter(pos[:, 0], pos[:, 1], pos[:, 2], 
                      c='blue', s=20, alpha=0.6, edgecolors='navy')
            
            # 绘制窗口
            self._draw_window(ax)
            
            # 设置标签和标题
            ax.set_xlabel('X (m)', fontsize=10)
            ax.set_ylabel('Y (m)', fontsize=10)
            ax.set_zlabel('Z (m)', fontsize=10)
            ax.set_title(f't = {t:.1f}s', fontsize=12, fontweight='bold')
            
            # 设置视角和范围
            ax.set_xlim(-30, 25)
            ax.set_ylim(-8, 8)
            ax.set_zlim(-8, 8)
            ax.view_init(elev=20, azim=-60)
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig('snapshots_3d.png', dpi=150, bbox_inches='tight')
        print("3D快照图已保存: snapshots_3d.png")
        plt.show()



    def analyze_density_distribution_snapshots(self, snapshot_times=[0, 5, 10, 20, 30, 45]):
        """分析关键时刻的密度分布快照，使用calculate_i_density_given_positions计算每个智能体的密度估计，然后进行插值和可视化。"""
        if not self.simulator.position_history:
            print("尚未运行仿真，无法分析密度分布。")
            return

        times = np.array(self.simulator.time_history)
        snapshot_indices, actual_times = [], []
        for t in snapshot_times:
            idx = np.argmin(np.abs(times - t))
            snapshot_indices.append(idx)
            actual_times.append(times[idx])

        positions_list = [self.simulator.position_history[idx] for idx in snapshot_indices]
        densities_list = [self.simulator.calculate_i_density_given_positions(pos) for pos in positions_list]

        all_densities = np.concatenate(densities_list)
        vmin, vmax = np.percentile(all_densities, [5, 95])

        n_snapshots = len(snapshot_indices)
        cols = min(3, n_snapshots)
        rows = int(np.ceil(n_snapshots / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.2 * rows), sharex=True, sharey=True)
        axes = np.atleast_1d(axes).ravel()

        last_tcf = None
        for ax, pos, density, t in zip(axes, positions_list, densities_list, actual_times):
            tri = Triangulation(pos[:, 0], pos[:, 1])
            last_tcf = ax.tricontourf(tri, density, levels=20, cmap='viridis', vmin=vmin, vmax=vmax)
            ax.scatter(pos[:, 0], pos[:, 1], c=density, cmap='viridis', vmin=vmin, vmax=vmax,
                        s=8, edgecolors='none', alpha=0.6)

            ax.axvline(x=self.simulator.x0, color='r', linestyle='--', linewidth=1.5)
            ax.add_patch(plt.Rectangle(
                (self.simulator.x0 - 0.5, -self.simulator.window_width / 2),
                1, self.simulator.window_width,
                fill=False, color='r', linewidth=1.5))
            ax.set_title(f't = {t:.2f}s')
            ax.set_xlabel('X (m)')
            ax.set_ylabel('Y (m)')
            ax.set_xlim(-30, 25)
            ax.set_ylim(-8, 8)
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.2)

        for ax in axes[len(snapshot_indices):]:
            ax.remove()

        if last_tcf is not None:
            cbar = fig.colorbar(last_tcf, ax=axes[:n_snapshots], shrink=0.85, label=r'$\rho_i = 1/\det(G_i)$')

        plt.suptitle('关键时刻密度分布快照（XY平面插值）', fontsize=16, fontweight='bold')
        plt.tight_layout(rect=[0, 0, 1, 0.97])
        plt.savefig('density_snapshots.png', dpi=150, bbox_inches='tight')
        plt.show()
        print("密度分布快照图已保存: density_snapshots.png")

    def _draw_window(self, ax):
        """在3D图中绘制窗口"""
        w = self.simulator.window_width / 2
        h = self.simulator.window_height / 2
        x = self.simulator.x0
        
        # 窗口四个角
        corners = np.array([
            [x, -w, -h], [x, w, -h],
            [x, w, h], [x, -w, h],
            [x, -w, -h]
        ])
        
        ax.plot(corners[:, 0], corners[:, 1], corners[:, 2],
               'r-', linewidth=3, label='窗口')
    

    def create_animation(self, filename='drone_swarm_animation.gif', fps=20):
        """创建动画并展示 det(G_i) 统计"""
        print("\n正在创建动画...")
        
        times = np.array(self.simulator.time_history)
        positions = self.simulator.position_history

        det_G_time_series = self.simulator.analyze_Gi_determinant_distribution()
        if det_G_time_series is None:
            print("无 det(G_i) 数据，取消动画。")
            return

        # 抽帧
        skip = max(1, len(times) // 200)
        times = times[::skip]
        positions = positions[::skip]
        det_G_time_series = det_G_time_series[::skip]

        det_mean = det_G_time_series.mean(axis=1)
        det_min = det_G_time_series.min(axis=1)
        det_max = det_G_time_series.max(axis=1)

        fig = plt.figure(figsize=(16, 5))
        gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 1.0, 1.2])
        ax1 = fig.add_subplot(gs[0, 0], projection='3d')
        ax2 = fig.add_subplot(gs[0, 1])
        ax3 = fig.add_subplot(gs[0, 2])

        def update(frame):
            ax1.clear()
            ax2.clear()
            ax3.clear()

            pos = positions[frame]
            t = times[frame]

            # 3D 视图
            ax1.scatter(pos[:, 0], pos[:, 1], pos[:, 2],
                        c='blue', s=15, alpha=0.6, edgecolors='navy')
            self._draw_window(ax1)
            ax1.set_xlabel('X (m)')
            ax1.set_ylabel('Y (m)')
            ax1.set_zlabel('Z (m)')
            ax1.set_title(f'3D视图 (t={t:.2f}s)', fontweight='bold')
            ax1.set_xlim(-30, 25)
            ax1.set_ylim(-8, 8)
            ax1.set_zlim(-8, 8)
            ax1.view_init(elev=20, azim=-60)
            ax1.grid(True, alpha=0.3)

            # 俯视图
            ax2.scatter(pos[:, 0], pos[:, 1], c='blue', s=15, alpha=0.6, edgecolors='navy')
            ax2.axvline(x=self.simulator.x0, color='r', linestyle='--', linewidth=2)
            ax2.add_patch(plt.Rectangle((self.simulator.x0 - 0.5, -self.simulator.window_width / 2),
                                        1, self.simulator.window_width,
                                        fill=False, color='r', linewidth=2))
            ax2.set_xlabel('X (m)')
            ax2.set_ylabel('Y (m)')
            ax2.set_title(f'俯视图 (t={t:.2f}s)', fontweight='bold')
            ax2.set_xlim(-30, 25)
            ax2.set_ylim(-8, 8)
            ax2.set_aspect('equal')
            ax2.grid(True, alpha=0.3)

            # det(G_i) 统计
            ax3.fill_between(times, det_min, det_max, color='orange', alpha=0.2, label='最小-最大')
            ax3.plot(times, det_mean, color='purple', linewidth=2, label='均值')
            ax3.axvline(t, color='k', linestyle='--', alpha=0.6, label='当前时刻')
            ax3.scatter([t], [det_mean[frame]], color='red', zorder=3)
            ax3.set_xlabel('时间 (s)')
            ax3.set_ylabel('det(G_i)')
            ax3.set_title('det(G_i) 分布统计', fontweight='bold')
            ax3.grid(True, alpha=0.3)
            ax3.legend(loc='upper right')

            return ax1, ax2, ax3

        anim = FuncAnimation(fig, update, frames=len(times),
                             interval=1000 / fps, blit=False)

        writer = PillowWriter(fps=fps)
        anim.save(filename, writer=writer)
        print(f"动画已保存: {filename}")
        plt.close()

# ============================================================================
# 主程序
# ============================================================================

def main():
    """主函数"""
    print("" + "*"*70)
    print("*" + " "*68 + "*")
    print("*" + "  期望系统数值模拟：8×8×8无人机立方体穿越窗口".center(66) + "  *")
    print("*" + " "*68 + "*")
    print("*" + "  速度场：u_dx=1, u_dy=u_dz=0.05·atan(x-x₀)·exp(-(x-x₀)²/100)·(y/z)".center(66) + "  *")
    print("*" + " "*68 + "*")
    print("*"*70)
    
    # 创建仿真器
    simulator = DesiredSystemSimulator()
    
    # 运行仿真
    simulator.simulate()
    
    # 创建可视化工具
    visualizer = Visualizer(simulator)
    
    # 1. 绘制速度场分析
    print("" + "="*70)
    print("1. 绘制速度场分析...")
    print("="*70)
    visualizer.plot_velocity_field()
    
    # 2. 绘制编队演化
    print("" + "="*70)
    print("2. 绘制编队演化...")
    print("="*70)
    visualizer.plot_formation_evolution()
    
    # 3. 绘制3D快照
    print("" + "="*70)
    print("3. 绘制3D快照...")
    print("="*70)
    visualizer.plot_snapshots_3d(snapshot_times=[0, 1, 5, 20, 30, 45])

    # 3a. 分析密度分布快照（可选）
    analyze_density = input("是否分析密度分布快照？(y/n): ").lower().strip()
    if analyze_density == 'y':
        print("" + "="*70)
        print("3a. 分析密度分布快照...")
        print("="*70)
        visualizer.analyze_density_distribution_snapshots(snapshot_times=[0, 1, 5, 20, 30, 45])2y
    
    # 4. 创建动画（可选，较耗时）
    create_anim = input("是否创建动画？(y/n): ").lower().strip()
    if create_anim == 'y':
        print("" + "="*70)
        print("4. 创建动画...")
        print("="*70)
        visualizer.create_animation(filename='drone_swarm_animation.gif', fps=20)
    
    print("" + "*"*70)
    print("*" + " "*68 + "*")
    print("*" + "  所有可视化完成！".center(66) + "  *")
    print("*" + " "*68 + "*")
    print("*"*70)
    print("生成的文件：")
    print("  - velocity_field_analysis.png  (速度场分析)")
    print("  - formation_evolution.png      (编队演化)")
    print("  - snapshots_3d.png             (3D快照)")
    if create_anim == 'y':
        print("  - drone_swarm_animation.gif    (动画)")
    print()

if __name__ == "__main__":
    main()
