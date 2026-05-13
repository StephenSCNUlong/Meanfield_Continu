import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.spatial import cKDTree, Voronoi, Delaunay
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================================
# 基于插值的密度估计器
# ============================================================================

class InterpolationDensityEstimator:
    """
    基于插值方法的密度估计器
    
    支持多种插值方法：
    1. 'voronoi': 基于Voronoi体积的局部密度估计
    2. 'shepard': Shepard插值（反距离加权）
    3. 'nearest': 最近邻插值
    """
    
    def __init__(self, method='kde', k_neighbors=20, power=2.0):
        """
        Args:
            method: 插值方法 ('voronoi', 'shepard', 'nearest')
            k_neighbors: 使用的邻居数量
            power: Shepard插值的幂次（通常为2）
        """
        self.method = method
        self.k_neighbors = k_neighbors
        self.power = power
        
        print(f"密度估计方法: {method}")
        print(f"邻居数量: {k_neighbors}")
        if method == 'shepard':
            print(f"Shepard幂次: {power}")
    
    def estimate(self, query_points, source_points):
        """
        估计查询点处的密度和密度梯度
        
        Args:
            query_points: (M, 3) 查询点（实际无人机位置）
            source_points: (N, 3) 源点（期望粒子位置）
            
        Returns:
            rho: (M,) 密度值
            grad_rho: (M, 3) 密度梯度
        """
        if self.method == 'voronoi':
            return self._estimate_voronoi(query_points, source_points)
        elif self.method == 'shepard':
            return self._estimate_shepard(query_points, source_points)
        elif self.method == 'nearest':
            return self._estimate_nearest(query_points, source_points)
        elif self.method == 'kde':
            return self._estimate_kde(query_points, source_points)
        else:
            raise ValueError(f"Unknown method: {self.method}")
    
    def _estimate_voronoi(self, query_points, source_points):
        """
        基于Voronoi体积的密度估计
        
        思想：
        1. 对于每个源粒子，计算其Voronoi单元的体积
        2. 密度 = 质量 / Voronoi体积
        3. 使用插值方法将密度值插值到查询点
        """
        M = query_points.shape[0]
        N = source_points.shape[0]
        
        # 计算每个源粒子的局部密度（基于k近邻体积估计）
        tree = cKDTree(source_points)
        source_densities = np.zeros(N)
        
        for i in range(N):
            # 找到k个最近邻
            distances, _ = tree.query(source_points[i], k=self.k_neighbors + 1)
            distances = distances[1:]  # 排除自己
            
            # 估计局部体积（使用k近邻的平均距离）
            avg_dist = np.mean(distances)
            volume = (4/3) * np.pi * avg_dist**3  # 球体体积
            
            # 密度 = 粒子数 / 体积
            source_densities[i] = self.k_neighbors / volume
        
        # 使用Shepard插值将源点的密度插值到查询点
        rho = np.zeros(M)
        grad_rho = np.zeros((M, 3))
        
        for i in range(M):
            # 找到查询点附近的源点
            distances, indices = tree.query(query_points[i], k=self.k_neighbors)
            
            if distances[0] < 1e-10:  # 查询点几乎与源点重合
                rho[i] = source_densities[indices[0]]
            else:
                # Shepard插值
                weights = 1.0 / (distances**self.power + 1e-10)
                weights /= np.sum(weights)
                
                rho[i] = np.sum(weights * source_densities[indices])
                
                # 计算梯度（使用有限差分近似）
                grad_rho[i] = self._compute_gradient_fd(
                    query_points[i], source_points, source_densities, tree
                )
        
        return rho, grad_rho
    
    def _estimate_shepard(self, query_points, source_points):
        """
        Shepard插值（反距离加权）
        
        ρ(x) = Σ wi(x) * ρi
        wi(x) = 1/||x-xi||^p / Σ 1/||x-xj||^p
        
        假设每个源粒子代表单位质量，局部密度通过邻居距离估计
        """
        M = query_points.shape[0]
        N = source_points.shape[0]
        
        tree = cKDTree(source_points)
        
        # 首先计算每个源粒子的局部密度
        source_densities = np.zeros(N)
        for i in range(N):
            distances, _ = tree.query(source_points[i], k=self.k_neighbors + 1)
            distances = distances[1:]  # 排除自己
            avg_dist = np.mean(distances)
            volume = (4/3) * np.pi * avg_dist**3
            source_densities[i] = self.k_neighbors / volume
        
        rho = np.zeros(M)
        grad_rho = np.zeros((M, 3))
        
        for i in range(M):
            distances, indices = tree.query(query_points[i], k=self.k_neighbors)
            
            if distances[0] < 1e-10:
                rho[i] = source_densities[indices[0]]
            else:
                # Shepard权重
                weights = 1.0 / (distances**self.power + 1e-10)
                weights /= np.sum(weights)
                
                # 密度插值
                rho[i] = np.sum(weights * source_densities[indices])
                
                # 梯度计算
                diff = source_points[indices] - query_points[i]  # (k, 3)
                
                # ∇ρ ≈ Σ (ρj - ρi) * wj * (xj - xi) / ||xj - xi||^2
                for j in range(len(indices)):
                    if distances[j] > 1e-10:
                        grad_rho[i] += (source_densities[indices[j]] - rho[i]) * \
                                      weights[j] * diff[j] / (distances[j]**2 + 1e-10)
        
        return rho, grad_rho
    
    def _estimate_nearest(self, query_points, source_points):
        """最近邻插值"""
        """
        输入:
            query_points: (M, 3) 查询点
            source_points: (N, 3) 源点
        输出:
            rho: (M,) 密度值
            grad_rho: (M, 3) 密度梯度
        
        """
        M = query_points.shape[0]
        N = source_points.shape[0]
        
        tree = cKDTree(source_points)
        
        # 计算源点密度
        source_densities = np.zeros(N)
        for i in range(N):
            distances, _ = tree.query(source_points[i], k=self.k_neighbors + 1)
            distances = distances[1:]
            avg_dist = np.mean(distances)
            volume = (4/3) * np.pi * avg_dist**3
            source_densities[i] = self.k_neighbors / volume
        
        # 最近邻插值
        distances, indices = tree.query(query_points, k=1)
        rho = source_densities[indices.flatten()]
        
        # 梯度估计
        grad_rho = np.zeros((M, 3))
        for i in range(M):
            grad_rho[i] = self._compute_gradient_fd(
                query_points[i], source_points, source_densities, tree
            )
        
        return rho, grad_rho
    
        
    def _estimate_kde(self, query_points, source_points):
        """
        [高级版] 自适应高斯核密度估计 (Adaptive Gaussian KDE)
        
        改进点：
        1. 使用自适应带宽：根据局部k近邻距离动态调整h
        2. 精度提升：解决了固定带宽在非均匀分布下的'过度平滑'或'欠平滑'问题
        """
        M = query_points.shape[0]
        N = source_points.shape[0]
        
        tree = cKDTree(source_points)
        rho = np.zeros(M)
        grad_rho = np.zeros((M, 3))
        
        # --- 步骤1：计算自适应带宽 ---
        # 计算每个源点到其第k个最近邻的距离，作为局部稀疏度的度量
        # alpha 是缩放因子，通常取 0.5 ~ 1.0 之间
        k_h = min(N - 1, self.k_neighbors)
        dists_h, _ = tree.query(source_points, k=k_h)
        


        # 取第k个邻居的距离作为基础带宽尺度
        base_h = dists_h[:, -1]  # (N,)
        
        # 归一化因子：维度 d=3
        # h_i = c * distance_to_kth_neighbor
        adaptive_h = base_h * 0.5  # 经验系数
        
        # 预计算平方和常数项
        h_sq = adaptive_h ** 2
        norm_consts = (2 * np.pi * h_sq) ** (-1.5)  # (N,)
        
        # --- 步骤2：执行密度估计 ---
        for i in range(M):
            # 查询点附近的源点
            k_query = min(N, self.k_neighbors * 2)
            dists, idxs = tree.query(query_points[i], k=k_query)
            
            # 获取对应的自适应带宽参数
            h2_local = h_sq[idxs]
            norm_local = norm_consts[idxs]
            
            # 高斯核: K(d) = norm * exp(-d^2 / (2*h^2))
            # 注意：这里的 h 是源点(source)处的带宽，也可以混合使用 (h_source + h_query)/2
            weights = norm_local * np.exp(- (dists**2) / (2 * h2_local))
            
            rho[i] = np.sum(weights)
            
            # 梯度计算 (Derivative of Gaussian)
            # ∇K(d) = K(d) * (-diff / h^2)
            diff = source_points[idxs] - query_points[i]
            scaling = -1.0 / h2_local
            
            grad_contributions = scaling[:, np.newaxis] * diff * weights[:, np.newaxis]
            grad_rho[i] = np.sum(grad_contributions, axis=0)
            
        return rho, grad_rho
    
    def _compute_gradient_fd(self, point, source_points, source_densities, tree, delta=0.1):
        """使用有限差分法计算梯度"""
        gradient = np.zeros(3)
        
        for dim in range(3):
            point_plus = point.copy()
            point_minus = point.copy()
            point_plus[dim] += delta
            point_minus[dim] -= delta
            
            # 在两个扰动点处插值密度
            rho_plus = self._interpolate_at_point(point_plus, source_points, 
                                                  source_densities, tree)
            rho_minus = self._interpolate_at_point(point_minus, source_points, 
                                                   source_densities, tree)
            
            gradient[dim] = (rho_plus - rho_minus) / (2 * delta)
        
        return gradient
    
    def _interpolate_at_point(self, point, source_points, source_densities, tree):
        """在单个点处插值密度"""
        distances, indices = tree.query(point, k=self.k_neighbors)
        
        if distances[0] < 1e-10:
            return source_densities[indices[0]]
        
        weights = 1.0 / (distances**self.power + 1e-10)
        weights /= np.sum(weights)
        
        return np.sum(weights * source_densities[indices])

# ============================================================================
# 期望系统的数值模拟（保持不变）
# ============================================================================

class DesiredSystemSimulator:
    """期望系统仿真器"""
    
    def __init__(self):
        self.n_per_side = 8
        self.n_total = self.n_per_side ** 3
        
        self.x0 = 0.0
        self.window_width = 5.0
        self.window_height = 5.0
        
        self.dt = 0.01
        self.t_start = 0.0
        self.t_end = 50.0
        
        self.initial_spacing = 1.0
        self.initial_x = -25.0
        
        self.positions = None
        self.time_history = []
        self.position_history = []
        
        self._initialize_positions()
    
    def _initialize_positions(self):
        """初始化8×8×8立方体编队"""
        grid_1d = np.linspace(0, 
                              (self.n_per_side - 1) * self.initial_spacing,
                              self.n_per_side)
        grid_1d -= grid_1d.mean()
        
        x, y, z = np.meshgrid(grid_1d, grid_1d, grid_1d, indexing='ij')
        
        self.positions = np.stack([
            x.ravel() + self.initial_x,
            y.ravel(),
            z.ravel()
        ], axis=-1)
        
        print(f"初始化完成：{self.n_total}个无人机")
        print(f"初始立方体中心: ({self.initial_x:.1f}, 0, 0)")
        print(f"立方体边长: {(self.n_per_side - 1) * self.initial_spacing:.1f}")
    
    def desired_velocity(self, positions):
        """计算期望速度场"""
        x = positions[:, 0]
        y = positions[:, 1]
        z = positions[:, 2]
        
        u_dx = np.ones_like(x)
        x_rel = x - self.x0
        atan_term = np.arctan(x_rel)
        exp_term = np.exp(-(x_rel**2) / 100.0)
        factor = 0.05 * atan_term * exp_term
        
        u_dy = factor * y
        u_dz = factor * z
        
        velocities = np.stack([u_dx, u_dy, u_dz], axis=-1)
        return velocities
    
    def euler_step(self):
        """欧拉法更新一步"""
        velocities = self.desired_velocity(self.positions)
        self.positions = self.positions + self.dt * velocities
    
    def simulate(self):
        """运行完整仿真"""
        print("\n" + "="*70)
        print("开始仿真期望系统")
        print("="*70)
        
        current_time = self.t_start
        step = 0
        save_interval = 10
        
        while current_time <= self.t_end:
            if step % save_interval == 0:
                self.time_history.append(current_time)
                self.position_history.append(self.positions.copy())
                
                if step % 500 == 0:
                    progress = 100 * current_time / self.t_end
                    mean_x = self.positions[:, 0].mean()
                    std_y = self.positions[:, 1].std()
                    std_z = self.positions[:, 2].std()
                    print(f"t={current_time:6.2f}s ({progress:5.1f}%) | "
                          f"x_mean={mean_x:6.2f} | "
                          f"y_std={std_y:5.2f} | "
                          f"z_std={std_z:5.2f}")
            
            self.euler_step()
            current_time += self.dt
            step += 1
        
        print(f"仿真完成！总步数: {step}")
        print(f"保存快照数: {len(self.time_history)}")

# ============================================================================
# 密度场可视化和比较
# ============================================================================

class DensityFieldVisualizer:
    """密度场可视化工具"""
    
    def __init__(self, simulator):
        self.simulator = simulator
    
    def compare_interpolation_methods(self, time_index=150):
        """比较不同插值方法的密度场"""
        print("" + "="*70)
        print("比较不同插值方法")
        print("="*70)
        
        # 获取期望粒子位置
        desired_positions = self.simulator.position_history[time_index]
        t = self.simulator.time_history[time_index]
        
        # 创建查询网格（在YZ平面上，固定x）
        x_slice = desired_positions[:, 0].mean()
        y_grid = np.linspace(-6, 6, 50)
        z_grid = np.linspace(-6, 6, 50)
        Y, Z = np.meshgrid(y_grid, z_grid)
        
        query_points = np.stack([
            np.full(Y.size, x_slice),
            Y.ravel(),
            Z.ravel()
        ], axis=-1)
        
        # 使用不同方法估计密度
        methods = ['voronoi', 'kde', 'nearest']
        densities = {}
        
        for method in methods:
            print(f"使用 {method} 方法...")
            estimator = InterpolationDensityEstimator(method=method, k_neighbors=15)
            rho, _ = estimator.estimate(query_points, desired_positions)
            densities[method] = rho.reshape(Y.shape)
        
        # 绘图
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        
        # 1. Voronoi方法
        im1 = axes[0, 0].contourf(Y, Z, densities['voronoi'], levels=20, cmap='viridis')
        axes[0, 0].scatter(desired_positions[:, 1], desired_positions[:, 2], 
                          c='red', s=5, alpha=0.5)
        axes[0, 0].set_xlabel('Y (m)')
        axes[0, 0].set_ylabel('Z (m)')
        axes[0, 0].set_title(f'Voronoi插值密度场 (t={t:.1f}s)', fontweight='bold')
        axes[0, 0].set_aspect('equal')
        plt.colorbar(im1, ax=axes[0, 0], label='密度')
        
        # 2. Shepard方法
        im2 = axes[0, 1].contourf(Y, Z, densities['shepard'], levels=20, cmap='viridis')
        axes[0, 1].scatter(desired_positions[:, 1], desired_positions[:, 2], 
                          c='red', s=5, alpha=0.5)
        axes[0, 1].set_xlabel('Y (m)')
        axes[0, 1].set_ylabel('Z (m)')
        axes[0, 1].set_title(f'Shepard插值密度场 (t={t:.1f}s)', fontweight='bold')
        axes[0, 1].set_aspect('equal')
        plt.colorbar(im2, ax=axes[0, 1], label='密度')
        
        # 3. 最近邻方法
        im3 = axes[1, 0].contourf(Y, Z, densities['nearest'], levels=20, cmap='viridis')
        axes[1, 0].scatter(desired_positions[:, 1], desired_positions[:, 2], 
                          c='red', s=5, alpha=0.5)
        axes[1, 0].set_xlabel('Y (m)')
        axes[1, 0].set_ylabel('Z (m)')
        axes[1, 0].set_title(f'最近邻插值密度场 (t={t:.1f}s)', fontweight='bold')
        axes[1, 0].set_aspect('equal')
        plt.colorbar(im3, ax=axes[1, 0], label='密度')
        
        # 4. 密度沿Y轴的剖面比较
        z_center_idx = len(z_grid) // 2
        for method in methods:
            axes[1, 1].plot(y_grid, densities[method][z_center_idx, :], 
                          label=method.capitalize(), linewidth=2)
        axes[1, 1].set_xlabel('Y (m)')
        axes[1, 1].set_ylabel('密度')
        axes[1, 1].set_title('密度剖面比较 (z=0切面)', fontweight='bold')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('density_interpolation_comparison.png', dpi=150, bbox_inches='tight')
        print("密度场比较图已保存: density_interpolation_comparison.png")
        plt.show()
    
    def visualize_density_evolution(self, method='shepard'):
        """可视化密度场随时间的演化"""
        print(f"使用 {method} 方法可视化密度演化...")
        
        estimator = InterpolationDensityEstimator(method=method, k_neighbors=15)
        
        # 选择几个关键时刻
        time_indices = [0, 50, 100, 150, 200, 250]
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.ravel()
        
        for idx, time_idx in enumerate(time_indices):
            if time_idx >= len(self.simulator.position_history):
                continue
            
            desired_positions = self.simulator.position_history[time_idx]
            t = self.simulator.time_history[time_idx]
            
            # 创建查询网格
            x_slice = desired_positions[:, 0].mean()
            y_grid = np.linspace(-6, 6, 40)
            z_grid = np.linspace(-6, 6, 40)
            Y, Z = np.meshgrid(y_grid, z_grid)
            
            query_points = np.stack([
                np.full(Y.size, x_slice),
                Y.ravel(),
                Z.ravel()
            ], axis=-1)
            
            # 估计密度
            rho, _ = estimator.estimate(query_points, desired_positions)
            rho = rho.reshape(Y.shape)
            
            # 绘图
            im = axes[idx].contourf(Y, Z, rho, levels=15, cmap='viridis')
            axes[idx].scatter(desired_positions[:, 1], desired_positions[:, 2], 
                            c='red', s=3, alpha=0.4)
            axes[idx].set_xlabel('Y (m)')
            axes[idx].set_ylabel('Z (m)')
            axes[idx].set_title(f't={t:.1f}s', fontweight='bold')
            axes[idx].set_aspect('equal')
            plt.colorbar(im, ax=axes[idx], label='ρ_d')
        
        fig.suptitle(f'期望密度场演化 ({method.capitalize()}插值)', 
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'density_evolution_{method}.png', dpi=150, bbox_inches='tight')
        print(f"密度演化图已保存: density_evolution_{method}.png")
        plt.show()

# ============================================================================
# 主程序
# ============================================================================

def main():
    """主函数"""
    print("\n" + "*"*70)
    print("*" + " "*68 + "*")
    print("*" + "  基于插值方法的密度场估计".center(66) + "  *")
    print("*" + " "*68 + "*")
    print("*"*70)
    
    # 1. 运行期望系统仿真
    simulator = DesiredSystemSimulator()
    simulator.simulate()
    
    # 2. 创建密度场可视化工具
    visualizer = DensityFieldVisualizer(simulator)
    
    # 3. 比较不同插值方法
    print("" + "="*70)
    print("1. 比较不同插值方法...")
    print("="*70)
    visualizer.compare_interpolation_methods(time_index=150)
    
    # 4. 可视化密度演化（使用Shepard方法）
    print("" + "="*70)
    print("2. 可视化密度场演化...")
    print("="*70)
    visualizer.visualize_density_evolution(method='shepard')
    
    # 5. 测试密度梯度计算
    print("" + "="*70)
    print("3. 测试密度梯度计算...")
    print("="*70)
    test_gradient_computation(simulator)
    
    print("" + "*"*70)
    print("*" + " "*68 + "*")
    print("*" + "  所有分析完成！".center(66) + "  *")
    print("*" + " "*68 + "*")
    print("*"*70)
    print("生成的文件：")
    print("  - density_interpolation_comparison.png  (插值方法比较)")
    print("  - density_evolution_shepard.png         (密度场演化)")
    print("  - density_gradient_test.png             (梯度计算测试)")
    print()

def test_gradient_computation(simulator):
    """测试密度梯度计算"""
    # 获取某个时刻的期望粒子位置
    desired_positions = simulator.position_history[150]
    
    # 创建测试查询点（沿Y轴的一条线）
    x_test = desired_positions[:, 0].mean()
    y_test = np.linspace(-5, 5, 50)
    z_test = np.zeros_like(y_test)
    query_points = np.stack([
        np.full(len(y_test), x_test),
        y_test,
        z_test
    ], axis=-1)

    # 使用KDE方法计算密度和梯度
    estimator = InterpolationDensityEstimator(method='kde', k_neighbors=15)
    rho, grad_rho = estimator.estimate(query_points, desired_positions)
    
    # 绘图
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # 密度
    axes[0].plot(y_test, rho, 'b-', linewidth=2)
    axes[0].set_xlabel('Y (m)', fontsize=12)
    axes[0].set_ylabel('ρ_d', fontsize=12)
    axes[0].set_title('密度分布', fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    
    # 密度梯度（Y方向分量）
    axes[1].plot(y_test, grad_rho[:, 1], 'r-', linewidth=2)
    axes[1].set_xlabel('Y (m)', fontsize=12)
    axes[1].set_ylabel('∂ρ_d/∂y', fontsize=12)
    axes[1].set_title('密度梯度（Y分量）', fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    axes[1].axhline(y=0, color='k', linestyle='--', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('density_gradient_test.png', dpi=150, bbox_inches='tight')
    print("梯度测试图已保存: density_gradient_test.png")
    plt.show()

if __name__ == "__main__":
    main()
