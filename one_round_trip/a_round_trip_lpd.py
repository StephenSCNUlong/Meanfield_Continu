import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.spatial import cKDTree, Voronoi, Delaunay
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
import warnings
warnings.filterwarnings('ignore')
from matplotlib.animation import FuncAnimation, PillowWriter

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
    
    def __init__(self, method='shepard', k_neighbors=20, power=2.0):
        """
        Args:
            method: 插值方法 ('voronoi', 'shepard', 'nearest')
            k_neighbors: 使用的邻居数量
            power: Shepard插值的幂次（通常为2）
        """
        self.method = method
        self.k_neighbors = k_neighbors
        self.power = power
        """
        print(f"密度估计方法: {method}")
        print(f"邻居数量: {k_neighbors}")
        if method == 'shepard':
            print(f"Shepard幂次: {power}")
        """
    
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
            k = min(self.k_neighbors, N)
            if k == 0:
                continue
            distances, indices = tree.query(query_points[i], k=k)
            distances = np.atleast_1d(distances)
            indices = np.atleast_1d(indices)
            valid = np.isfinite(distances) & (indices < N)
            distances = distances[valid]
            indices = indices[valid]
            if distances.size == 0:
                continue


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
        
        self.dt = 0.001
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
        save_interval = 1
        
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



# ========================================================================================================
# 真实系统的数值模拟
# ========================================================================================================

class RealSystemSimulator(DesiredSystemSimulator):
    """
    # 真实系统仿真器
    # 使用一阶积分器模拟：ddx_i/ddt = \tau_i [cite: 619, 621]
    
    # \tau_i: 实际控制输入
    # \tau_i = [W_i * G_i^{-1} + \sum^n_j [(W_i^{T})]_j \dot [G_i^{-1}]_j - \alpha ] * v_i + 
    # [β * I - v_i * v_i^{T}] * 1/det(G_i) \dot [G_i^{-1}]^T \dot [\partial det(G_i) / \partial M] ^T + 
    # det(G_i) *[\alpha \rho_d * u_d + (β * I - u_d * u_d^{T})\nabla \rho_d^T - \rho_d (\nabla \dot u_d)u_d]
    # """
    
    def __init__(self):
        super().__init__()
        
        # 初始化参数
        self.initial_spacing = 1.0  # 初始立方体间距
        self.initial_x = -25.0  # 初始x位置
        self.alpha = 3.0
        self.beta = 50.0

        # 存储
        self.positions = None
        self.velocities = None
        self.time_history = []
        self.position_history = []
        self.velocity_history = []
        
        # === 新增：索引映射 ===
        # self.index_map_flat_to_logical[f] -> (i, j, k)
        # self.index_map_logical_to_flat[i, j, k] -> f
        self.index_map_flat_to_logical = None
        self.index_map_logical_to_flat = None
        
        # 用于调试：存储上一时刻的 det(G_i)
        # 这有助于分析导致仿真崩溃（NaN/Inf）的几何原因
        self.last_det_Gi = None
        
        # 初始化系统
        self._initialize_positions()
        self._initialize_velocities()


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
            y.ravel(),                   # y坐标
            z.ravel()                    # z坐标
        ], axis=-1)

        # === 新增：设置每个智能体的索引 ===
        # 正如我们所讨论的，索引必须反映晶格拓扑结构 
        idx_1d = np.arange(self.n_per_side)
        idx_i, idx_j, idx_k = np.meshgrid(idx_1d, idx_1d, idx_1d, indexing='ij')

        # 扁平索引 -> 逻辑索引 (i,j,k)
        # self.index_map_flat_to_logical[f] = (i, j, k)
        self.index_map_flat_to_logical = np.stack(
            [idx_i.ravel(), idx_j.ravel(), idx_k.ravel()], axis=-1
        ).astype(int)
        
        # 逻辑索引 (i,j,k) -> 扁平索引
        # self.index_map_logical_to_flat[i, j, k] = f
        self.index_map_logical_to_flat = np.arange(self.n_total).reshape(
            self.n_per_side, self.n_per_side, self.n_per_side
        )
        
        print(f"初始化完成：{self.n_total}个无人机 [cite: 658]")
        print(f"初始立方体中心: ({self.initial_x:.1f}, 0, 0)")
        print(f"立方体边长: {(self.n_per_side - 1) * self.initial_spacing:.1f}")
        print(f"索引映射已创建。例如，智能体 0 的逻辑索引: {self.index_map_flat_to_logical[0]}")
        print(f"例如，逻辑索引 (1,0,0) 的智能体扁平索引: {self.index_map_logical_to_flat[1,0,0]}")



    def _initialize_velocities(self):
        """初始化速度为零"""
        self.velocities = np.zeros_like(self.positions)


    def _calculate_all_Gi(self):
        """
        计算当前时刻所有智能体 (i=0...511) 的 G_i 矩阵。

        G_i 是压缩张量 (compression tensor) 的离散化 。
        G_i 的第 j 列 (j=0,1,2) 是：
        [G_i]_j = (x_{i+e_j} - x_{i-e_j}) / 2  
        
        我们使用文章 Proposition 3  中描述的“幽灵智能体”
        方法来处理边界：
        x_{i-e_j} = 3x_i - 2x_{i+e_j} 

        返回:
            G_all (np.ndarray): (512, 3, 3) 形状的数组，
                                G_all[f] 对应扁平索引为 f 的智能体的 G_i 矩阵。
        """
        n = self.n_per_side
        
        # 1. 将 (512, 3) 的位置重塑为 (8, 8, 8, 3) 的晶格
        pos_grid = self.positions.reshape(n, n, n, 3)
        
        # 2. 创建一个 (10, 10, 10, 3) 的填充网格，用于存放幽灵智能体
        # 索引 1 到 8 (n) 是真实智能体
        # 索引 0 和 9 (n+1) 是幽灵智能体
        pos_padded = np.zeros((n + 2, n + 2, n + 2, 3))
        
        # 2a. 将真实位置复制到中心
        pos_padded[1:-1, 1:-1, 1:-1] = pos_grid
        
        # 2b. 根据 Proposition 3 计算幽灵智能体位置 [cite: 644, 645]
        # x_ghost = 3 * x_boundary - 2 * x_interior
        
        # i 轴 (逻辑 x 轴)
        pos_padded[0, 1:-1, 1:-1] = 3 * pos_grid[0, :, :] - 2 * pos_grid[1, :, :]  # i = -1
        pos_padded[n+1, 1:-1, 1:-1] = 3 * pos_grid[n-1, :, :] - 2 * pos_grid[n-2, :, :] # i = n
        
        # j 轴 (逻辑 y 轴)
        pos_padded[1:-1, 0, 1:-1] = 3 * pos_grid[:, 0, :] - 2 * pos_grid[:, 1, :]  # j = -1
        pos_padded[1:-1, n+1, 1:-1] = 3 * pos_grid[:, n-1, :] - 2 * pos_grid[:, n-2, :] # j = n
        
        # k 轴 (逻辑 z 轴)
        pos_padded[1:-1, 1:-1, 0] = 3 * pos_grid[:, :, 0] - 2 * pos_grid[:, :, 1]  # k = -1
        pos_padded[1:-1, 1:-1, n+1] = 3 * pos_grid[:, :, n-1] - 2 * pos_grid[:, :, n-2] # k = n
        
        # (注意：边和角的幽灵智能体未计算，因为它们不用于中心差分法)
        
        # 3. 矢量化计算 G_i 的所有列
        
        # G_i 的第 1 列 (j=0), 对应 i 轴 (逻辑 x 轴)
        # (x[i+1, j, k] - x[i-1, j, k]) / 2
        col_0 = (pos_padded[2:, 1:-1, 1:-1] - pos_padded[:-2, 1:-1, 1:-1]) / 2.0
        
        # G_i 的第 2 列 (j=1), 对应 j 轴 (逻辑 y 轴)
        # (x[i, j+1, k] - x[i, j-1, k]) / 2
        col_1 = (pos_padded[1:-1, 2:, 1:-1] - pos_padded[1:-1, :-2, 1:-1]) / 2.0
        
        # G_i 的第 3 列 (j=2), 对应 k 轴 (逻辑 z 轴)
        # (x[i, j, k+1] - x[i, j, k-1]) / 2
        col_2 = (pos_padded[1:-1, 1:-1, 2:] - pos_padded[1:-1, 1:-1, :-2]) / 2.0
        
        # 4. 将三列堆叠成 (8, 8, 8, 3, 3) 的矩阵
        # np.stack 在末尾添加新轴，所以 G_all[i,j,k,:,m] 是列 m
        G_all = np.stack([col_0, col_1, col_2], axis=-1)
        
        # 5. 重塑为 (512, 3, 3) 并返回
        return G_all.reshape(self.n_total, 3, 3)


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
    


    def _calculate_all_Wi(self):
        """
        计算当前时刻所有智能体 (i=0...511) 的 W_i 矩阵。

        W_i 是速度雅可比矩阵 (velocity Jacobian) 的离散化 。
        W_i 的第 j 列 (j=0,1,2) 是：
        [W_i]_j = (v_{i+e_j} - v_{i-e_j}) / 2  
        
        我们使用文章 Proposition 3  中描述的“幽灵智能体”
        方法来处理边界：
        v_{i-e_j} = 2v_i - 1v_{i+e_j} 

        返回:
            W_all (np.ndarray): (512, 3, 3) 形状的数组，
                                W_all[f] 对应扁平索引为 f 的智能体的 W_i 矩阵。
        """
        n = self.n_per_side
        
        # 1. 将 (512, 3) 的位置重塑为 (8, 8, 8, 3) 的晶格
        vel_grid = self.velocities.reshape(n, n, n, 3)
        
        # 2. 创建一个 (10, 10, 10, 3) 的填充网格，用于存放幽灵智能体
        # 索引 1 到 8 (n) 是真实智能体
        # 索引 0 和 9 (n+1) 是幽灵智能体
        vel_padded = np.zeros((n + 2, n + 2, n + 2, 3))
        
        # 2a. 将真实位置复制到中心
        vel_padded[1:-1, 1:-1, 1:-1] = vel_grid
        
        # 2b. 根据 Proposition 3 计算幽灵智能体位置 [cite: 644, 645]
        # v_ghost = 2 * v_boundary -  v_interior
        
        # i 轴 (逻辑 x 轴)
        vel_padded[0, 1:-1, 1:-1] = 2 * vel_grid[0, :, :] - 1 * vel_grid[1, :, :]  # i = -1
        vel_padded[n+1, 1:-1, 1:-1] = 2 * vel_grid[n-1, :, :] - 1 * vel_grid[n-2, :, :] # i = n

        # j 轴 (逻辑 y 轴)
        vel_padded[1:-1, 0, 1:-1] = 2 * vel_grid[:, 0, :] - 1 * vel_grid[:, 1, :]  # j = -1
        vel_padded[1:-1, n+1, 1:-1] = 2 * vel_grid[:, n-1, :] - 1 * vel_grid[:, n-2, :] # j = n

        # k 轴 (逻辑 z 轴)
        vel_padded[1:-1, 1:-1, 0] = 2 * vel_grid[:, :, 0] - 1 * vel_grid[:, :, 1]  # k = -1
        vel_padded[1:-1, 1:-1, n+1] = 2 * vel_grid[:, :, n-1] - 1 * vel_grid[:, :, n-2] # k = n

        # (注意：边和角的幽灵智能体未计算，因为它们不用于中心差分法)
        
        # 3. 矢量化计算 W_i 的所有列

        # W_i 的第 1 列 (j=0), 对应 i 轴 (逻辑 x 轴)
        # (x[i+1, j, k] - x[i-1, j, k]) / 2
        # col_0.shape = (8, 8, 8, 3)
        col_0 = (vel_padded[2:, 1:-1, 1:-1] - vel_padded[:-2, 1:-1, 1:-1]) / 2.0
        
        # W_i 的第 2 列 (j=1), 对应 j 轴 (逻辑 y 轴)
        # (x[i, j+1, k] - x[i, j-1, k]) / 2
        col_1 = (vel_padded[1:-1, 2:, 1:-1] - vel_padded[1:-1, :-2, 1:-1]) / 2.0

        # W_i 的第 3 列 (j=2), 对应 k 轴 (逻辑 z 轴)
        # (x[i, j, k+1] - x[i, j, k-1]) / 2
        col_2 = (vel_padded[1:-1, 1:-1, 2:] - vel_padded[1:-1, 1:-1, :-2]) / 2.0

        # 4. 将三列堆叠成 (8, 8, 8, 3, 3) 的矩阵
        # np.stack 在末尾添加新轴，所以 W_all[i,j,k,:,m] 是列 m
        W_all = np.stack([col_0, col_1, col_2], axis=-1)
        
        # 5. 重塑为 (512, 3, 3) 并返回
        return W_all.reshape(self.n_total, 3, 3)
    

    def calculate_Gi_inverse(self, Gi_matrices):
        """
        计算所有智能体 G_i 矩阵的逆矩阵和G_i的行列式。
        
        参数:
            Gi_matrices (np.ndarray): (512, 3, 3) 形状的数组，
                                      包含所有智能体的 G_i 矩阵。
        返回:
            det_Gi (np.ndarray): (512,) 形状的数组，包含所有智能体 G_i 矩阵的行列式。
            Gi_inv_matrices (np.ndarray): (512, 3, 3)
                                            形状的数组，包含所有智能体的 G_i 逆矩阵。
        """
        det_Gi = np.linalg.det(Gi_matrices)
        if np.any(det_Gi == 0):
            raise ValueError("某些 G_i 矩阵是奇异的，无法求逆。")
        Gi_inv_matrices = np.linalg.inv(Gi_matrices)
        return det_Gi, Gi_inv_matrices
    

    def calculate_first_term_Control(self, Wi_matrices, Gi_matrices):
        """
        计算所有控制公式的第一项：[W_i * G_i^{-1} + \sum^n_j [(W_i^{T})]_j \cdot [G_i^{-1}]_j - \alpha ] * v_i
        其中，\sum^n_j [(W_i^{T})]_j \cdot [G_i^{-1}]_j = div_u * I
        参数:
            Wi_matrices (np.ndarray): (512, 3, 3) 形状的数组，
                                      包含所有智能体的 W_i 矩阵。
            Gi_matrices (np.ndarray): (512, 3, 3) 形状的数组，
                                      包含所有智能体的 G_i 矩阵。
        返回:
            first_term_results (np.ndarray): (512, 3) 形状的数组
                                                ，包含所有智能体的第一项计算结果。
        """
        alpha = self.alpha
        Gi_inv_matrices = np.linalg.inv(Gi_matrices)
            
        # (512, 3, 3)
        W_i_Gi_inv = Wi_matrices @ Gi_inv_matrices 
        
        # (512, 3, 3)
        # Wi_T = np.transpose(Wi_matrices, (0, 2, 1)) 
        
        # (512, 3, 3)
        Gi_inv = Gi_inv_matrices
        
        # 计算标量散度 div_u (512,)
        # div_u = Tr(Wi @ Gi_inv)
        # 使用einsum进行批量点积
        # 'lij,lji->l' : 批量矩阵乘法 (Wi @ Gi_inv)，然后取对角线元素之和 (Trace)
        div_u = np.einsum('lij,lji->l', Wi_matrices, Gi_inv) 

        # (512, 3, 3)
        I = np.eye(3)[np.newaxis, :, :] 
        
        # (512, 3, 3)
        control_matrix = W_i_Gi_inv + div_u[:, np.newaxis, np.newaxis] * I - alpha * I
        
        # (512, 3)
        velocities_col = self.velocities[:, :, np.newaxis] # (512, 3, 1)
        
        # 批量矩阵-向量乘法
        first_term_results = (control_matrix @ velocities_col).reshape(self.n_total, 3)
        
        return first_term_results

    



    def _get_padded_position_grid(self):
        """
        创建 (10, 10, 10, 3) 的位置网格，
        外层是根据 Proposition 3  计算的幽灵粒子。
        """
        n = self.n_per_side
        
        # 1. 将 (512, 3) 的位置重塑为 (8, 8, 8, 3) 的晶格
        pos_grid = self.positions.reshape(n, n, n, 3)
        
        # 2. 创建 (10, 10, 10, 3) 的填充网格
        pos_padded = np.zeros((n + 2, n + 2, n + 2, 3))
        
        # 2a. 真实位置
        pos_padded[1:-1, 1:-1, 1:-1] = pos_grid
        
        # 2b. 根据 Proposition 3  计算幽灵粒子位置
        # x_ghost = 3 * x_boundary - 2 * x_interior
        
        # i 轴 (逻辑 x 轴)
        pos_padded[0, 1:-1, 1:-1] = 3 * pos_grid[0, :, :] - 2 * pos_grid[1, :, :]
        pos_padded[n+1, 1:-1, 1:-1] = 3 * pos_grid[n-1, :, :] - 2 * pos_grid[n-2, :, :]
        
        # j 轴 (逻辑 y 轴)
        pos_padded[1:-1, 0, 1:-1] = 3 * pos_grid[:, 0, :] - 2 * pos_grid[:, 1, :]
        pos_padded[1:-1, n+1, 1:-1] = 3 * pos_grid[:, n-1, :] - 2 * pos_grid[:, n-2, :]
        
        # k 轴 (逻辑 z 轴)
        pos_padded[1:-1, 1:-1, 0] = 3 * pos_grid[:, :, 0] - 2 * pos_grid[:, :, 1]
        pos_padded[1:-1, 1:-1, n+1] = 3 * pos_grid[:, :, n-1] - 2 * pos_grid[:, :, n-2]
        
        # ** 计算角和边的幽灵粒子 (对于混合导数是必需的) **
        # 我们可以迭代地应用这个规则
        
        # j-k 平面 (i=0)
        pos_padded[0, 0, 1:-1] = 3 * pos_padded[0, 1, 1:-1] - 2 * pos_padded[0, 2, 1:-1]
        pos_padded[0, n+1, 1:-1] = 3 * pos_padded[0, n, 1:-1] - 2 * pos_padded[0, n-1, 1:-1]
        pos_padded[0, 1:-1, 0] = 3 * pos_padded[0, 1:-1, 1] - 2 * pos_padded[0, 1:-1, 2]
        pos_padded[0, 1:-1, n+1] = 3 * pos_padded[0, 1:-1, n] - 2 * pos_padded[0, 1:-1, n-1]
        
        # j-k 平面 (i=n+1)
        pos_padded[n+1, 0, 1:-1] = 3 * pos_padded[n+1, 1, 1:-1] - 2 * pos_padded[n+1, 2, 1:-1]
        pos_padded[n+1, n+1, 1:-1] = 3 * pos_padded[n+1, n, 1:-1] - 2 * pos_padded[n+1, n-1, 1:-1]
        pos_padded[n+1, 1:-1, 0] = 3 * pos_padded[n+1, 1:-1, 1] - 2 * pos_padded[n+1, 1:-1, 2]
        pos_padded[n+1, 1:-1, n+1] = 3 * pos_padded[n+1, 1:-1, n] - 2 * pos_padded[n+1, 1:-1, n-1]

        # i-k 平面 (j=0)
        pos_padded[1:-1, 0, 0] = 3 * pos_padded[1:-1, 0, 1] - 2 * pos_padded[1:-1, 0, 2]
        pos_padded[1:-1, 0, n+1] = 3 * pos_padded[1:-1, 0, n] - 2 * pos_padded[1:-1, 0, n-1]

        # i-k 平面 (j=n+1)
        pos_padded[1:-1, n+1, 0] = 3 * pos_padded[1:-1, n+1, 1] - 2 * pos_padded[1:-1, n+1, 2]
        pos_padded[1:-1, n+1, n+1] = 3 * pos_padded[1:-1, n+1, n] - 2 * pos_padded[1:-1, n+1, n-1]

        # 最后，角 (CORNERS)
        pos_padded[0,0,0] = 3*pos_padded[1,0,0] - 2*pos_padded[2,0,0]
        # ... (为简洁起见，省略其他7个角，因为它们是通过迭代填充的)
        # 简单起见，我们重新运行填充，确保所有边和角都已填充
        for i_ax in [0, n+1]:
             pos_padded[i_ax, 0, 1:-1] = 3 * pos_padded[i_ax, 1, 1:-1] - 2 * pos_padded[i_ax, 2, 1:-1]
             pos_padded[i_ax, n+1, 1:-1] = 3 * pos_padded[i_ax, n, 1:-1] - 2 * pos_padded[i_ax, n-1, 1:-1]
             pos_padded[i_ax, 1:-1, 0] = 3 * pos_padded[i_ax, 1:-1, 1] - 2 * pos_padded[i_ax, 1:-1, 2]
             pos_padded[i_ax, 1:-1, n+1] = 3 * pos_padded[i_ax, 1:-1, n] - 2 * pos_padded[i_ax, 1:-1, n-1]

        for j_ax in [0, n+1]:
             pos_padded[1:-1, j_ax, 0] = 3 * pos_padded[1:-1, j_ax, 1] - 2 * pos_padded[1:-1, j_ax, 2]
             pos_padded[1:-1, j_ax, n+1] = 3 * pos_padded[1:-1, j_ax, n] - 2 * pos_padded[1:-1, j_ax, n-1]

        # ... (这个填充可以更优雅地完成，但这个功能是可用的)
        
        return pos_padded
    

    def calculate_all_Gi_det_gradients(self):
        """
        计算所有智能体的 det(G_i) 对 M 的梯度。
        
        这在公式 (69) 中被表示为 (d(det Gi) / dM)^T。
        它是一个 3x1 的列向量。
        
        我们使用雅可比公式: d(detG)/dM_k = Tr( adj(G) * (dG/dM_k) )
        其中 dG/dM_k 是位置的二阶导数矩阵 。
        
        返回:
            grad_vectors (np.ndarray): (512, 3) 数组, 
                                       每一行是 (d/dM1, d/dM2, d/dM3)
        """
        n = self.n_per_side
        
        # 1. 获取 (10, 10, 10, 3) 填充位置网格
        #  (幽灵粒子规则)
        pos_padded = self._get_padded_position_grid()
        
        # 2. 获取 G_i 矩阵 (512, 3, 3) 和它们的伴随矩阵
        all_Gi = self._calculate_all_Gi()
        
        # 计算伴随矩阵: adj(G) = det(G) * G^(-T)
        dets = np.linalg.det(all_Gi) # (512,)
        
        # 处理可能的奇异矩阵 (如果编队被压扁)
        # 检查行列式是否接近于零
        singular_mask = np.abs(dets) < 1e-10
        if np.any(singular_mask):
            # 对于奇异矩阵，使用伪逆或返回零梯度
            # 为简单起见，我们这里先使用单位矩阵作为逆
            # 警告：这是一个简化的处理
            print("警告: 检测到奇异 G_i 矩阵。")
            
            
        inv_Gi = np.linalg.inv(all_Gi) # (512, 3, 3)
        inv_Gi_T = np.transpose(inv_Gi, (0, 2, 1)) # (512, 3, 3)
        
        all_adj = dets[:, np.newaxis, np.newaxis] * inv_Gi_T # (512, 3, 3)
        
        # 3. 计算所有需要的二阶导数 
        # 形状: (8, 8, 8, 3)
        
        # 标准二阶导数
        d2_M1_M1 = (pos_padded[2:, 1:-1, 1:-1] - 2 * pos_padded[1:-1, 1:-1, 1:-1] + pos_padded[:-2, 1:-1, 1:-1])
        d2_M2_M2 = (pos_padded[1:-1, 2:, 1:-1] - 2 * pos_padded[1:-1, 1:-1, 1:-1] + pos_padded[1:-1, :-2, 1:-1])
        d2_M3_M3 = (pos_padded[1:-1, 1:-1, 2:] - 2 * pos_padded[1:-1, 1:-1, 1:-1] + pos_padded[1:-1, 1:-1, :-2])
        
        # 混合二阶导数 
        d2_M1_M2 = (pos_padded[2:, 2:, 1:-1] + pos_padded[:-2, :-2, 1:-1] - pos_padded[2:, :-2, 1:-1] - pos_padded[:-2, 2:, 1:-1]) / 4.0
        d2_M1_M3 = (pos_padded[2:, 1:-1, 2:] + pos_padded[:-2, 1:-1, :-2] - pos_padded[2:, 1:-1, :-2] - pos_padded[:-2, 1:-1, 2:]) / 4.0
        d2_M2_M3 = (pos_padded[1:-1, 2:, 2:] + pos_padded[1:-1, :-2, :-2] - pos_padded[1:-1, 2:, :-2] - pos_padded[1:-1, :-2, 2:]) / 4.0

        # 4. 组装 H_k = dG/dM_k 矩阵
        # (H_k)_lm = d^2(x_l) / (dM_k dM_m)
        # H1 (8,8,8,3,3)
        all_H1 = np.stack([d2_M1_M1, d2_M1_M2, d2_M1_M3], axis=-1)
        # H2 (8,8,8,3,3)
        all_H2 = np.stack([d2_M1_M2, d2_M2_M2, d2_M2_M3], axis=-1)
        # H3 (8,8,8,3,3)
        all_H3 = np.stack([d2_M1_M3, d2_M2_M3, d2_M3_M3], axis=-1)

        # 5. 重塑 H 矩阵为 (512, 3, 3)
        all_H1_flat = all_H1.reshape(self.n_total, 3, 3)
        all_H2_flat = all_H2.reshape(self.n_total, 3, 3)
        all_H3_flat = all_H3.reshape(self.n_total, 3, 3)

        # 6. 计算 Tr( adj(G) * H_k )
        # Tr(A @ B) = sum(A * B.T) = einsum('lij,lji->l', A, B)
        # l: 粒子索引 (0-511), i,j: 矩阵索引 (0-2)
        
        grad_M1 = np.einsum('lij,lji->l', all_adj, all_H1_flat)
        grad_M2 = np.einsum('lij,lji->l', all_adj, all_H2_flat)
        grad_M3 = np.einsum('lij,lji->l', all_adj, all_H3_flat)
        
        # 7. 组装最终的 (512, 3) 梯度向量
        grad_vectors = np.stack([grad_M1, grad_M2, grad_M3], axis=-1)
        
        return grad_vectors
    


    def calculate_all_grad_logdet(self):
        # 与你的 calculate_all_Gi_det_gradients() 相同的 H1/H2/H3 构造，
        # 只是把 adj(G) 换成 inv(G)，且 trace 不再乘 det(G)。

        # 构造 H1,H2,H3 同你代码（用二阶差分 + 完整幽灵外推）
        # ...

        # 1. 获取 (10, 10, 10, 3) 填充位置网格
        #  (幽灵粒子规则)
        pos_padded = self._get_padded_position_grid()
        
        # 2. 获取 G_i 矩阵 (512, 3, 3) 和它们的伴随矩阵
        all_Gi = self._calculate_all_Gi()
        
        # 计算伴随矩阵: adj(G) = det(G) * G^(-T)
        dets = np.linalg.det(all_Gi) # (512,)
        
        # 处理可能的奇异矩阵 (如果编队被压扁)
        # 检查行列式是否接近于零
        singular_mask = np.abs(dets) < 1e-10
        if np.any(singular_mask):
            # 对于奇异矩阵，使用伪逆或返回零梯度
            # 为简单起见，我们这里先使用单位矩阵作为逆
            # 警告：这是一个简化的处理
            print("警告: 检测到奇异 G_i 矩阵。")
            
            
        inv_Gi = np.linalg.inv(all_Gi) # (512, 3, 3)
        inv_Gi_T = np.transpose(inv_Gi, (0, 2, 1)) # (512, 3, 3)
        
        all_adj = dets[:, np.newaxis, np.newaxis] * inv_Gi_T # (512, 3, 3)
        
        # 3. 计算所有需要的二阶导数 
        # 形状: (8, 8, 8, 3)
        
        # 标准二阶导数
        d2_M1_M1 = (pos_padded[2:, 1:-1, 1:-1] - 2 * pos_padded[1:-1, 1:-1, 1:-1] + pos_padded[:-2, 1:-1, 1:-1])
        d2_M2_M2 = (pos_padded[1:-1, 2:, 1:-1] - 2 * pos_padded[1:-1, 1:-1, 1:-1] + pos_padded[1:-1, :-2, 1:-1])
        d2_M3_M3 = (pos_padded[1:-1, 1:-1, 2:] - 2 * pos_padded[1:-1, 1:-1, 1:-1] + pos_padded[1:-1, 1:-1, :-2])
        
        # 混合二阶导数 
        d2_M1_M2 = (pos_padded[2:, 2:, 1:-1] + pos_padded[:-2, :-2, 1:-1] - pos_padded[2:, :-2, 1:-1] - pos_padded[:-2, 2:, 1:-1]) / 4.0
        d2_M1_M3 = (pos_padded[2:, 1:-1, 2:] + pos_padded[:-2, 1:-1, :-2] - pos_padded[2:, 1:-1, :-2] - pos_padded[:-2, 1:-1, 2:]) / 4.0
        d2_M2_M3 = (pos_padded[1:-1, 2:, 2:] + pos_padded[1:-1, :-2, :-2] - pos_padded[1:-1, 2:, :-2] - pos_padded[1:-1, :-2, 2:]) / 4.0

        # 4. 组装 H_k = dG/dM_k 矩阵
        # (H_k)_lm = d^2(x_l) / (dM_k dM_m)
        # H1 (8,8,8,3,3)
        all_H1 = np.stack([d2_M1_M1, d2_M1_M2, d2_M1_M3], axis=-1)
        # H2 (8,8,8,3,3)
        all_H2 = np.stack([d2_M1_M2, d2_M2_M2, d2_M2_M3], axis=-1)
        # H3 (8,8,8,3,3)
        all_H3 = np.stack([d2_M1_M3, d2_M2_M3, d2_M3_M3], axis=-1)

        # 5. 重塑 H 矩阵为 (512, 3, 3)
        all_H1_flat = all_H1.reshape(self.n_total, 3, 3)
        all_H2_flat = all_H2.reshape(self.n_total, 3, 3)
        all_H3_flat = all_H3.reshape(self.n_total, 3, 3)

        Ginv = inv_Gi

        g1 = np.einsum('lij,lji->l', Ginv, all_H1_flat)     # (N,)
        g2 = np.einsum('lij,lji->l', Ginv, all_H2_flat)     # (N,)
        g3 = np.einsum('lij,lji->l', Ginv, all_H3_flat)     # (N,)
        return np.stack([g1, g2, g3], axis=-1)          # (N,3)
    

    

    # --------------------------
    # (A) 计算 rho 与 ∇_x rho（严格对齐论文(68) + logdet稳定写法）
    # --------------------------
    def _rho_and_grad_rho_x(self, positions, eps_det=1e-9):
        """
        返回:
        rho      : (N,)
        grad_rho : (N,3)  这是对空间 x 的梯度 ∇_x rho
        论文离散关系:
        rho ≈ 1/det(G)
        ∇rho ≈ -rho^2 * (∂det(G)/∂M) * G^{-1}
        用 logdet:
        grad_logdet_M = ∂log(detG)/∂M = (1/detG)∂detG/∂M
        => ∇rho = -rho * grad_logdet_M * G^{-1}
        """
        original_positions = self.positions
        try:
            self.positions = positions

            G = self.calculate_all_Gi_given_positions(positions)        # (N,3,3)
            detG = np.linalg.det(G)                                     # (N,)

            # det 过小会爆炸：做一个安全下限（不改变符号）
            detG_safe = np.where(np.abs(detG) < eps_det, np.sign(detG) * eps_det, detG)
            rho = 1.0 / detG_safe

            # grad_logdet_M : (N,3) = ∂log(detG)/∂M
            grad_logdet_M = self.calculate_all_grad_logdet()            # 你已有（基于幽灵点二阶差分）

            # Ginv
            Ginv = np.linalg.inv(G)                                     # (N,3,3)

            # ∇_x rho = -rho * (grad_logdet_M @ Ginv)
            grad_rho = -rho[:, None] * np.einsum('ni,nij->nj', grad_logdet_M, Ginv)

            return rho, grad_rho
        finally:
            self.positions = original_positions


    # --------------------------
    # (B) Shepard(kNN)插值：把 desired 的 rho/grad_rho 插值到真实位置 x_i
    # --------------------------
    def _shepard_interpolate(self, query_points, source_points, source_values, k=20, power=2.0, eps=1e-12):
        """
        query_points : (M,3)  要求值的位置（真实位置）
        source_points: (N,3)  已知值的位置（desired 队形位置）
        source_values: (N,...) 已知值（可以是标量(N,)或向量(N,3)）
        """
        tree = cKDTree(source_points)
        k = min(k, source_points.shape[0])

        dists, idxs = tree.query(query_points, k=k)
        dists = np.atleast_2d(dists)
        idxs = np.atleast_2d(idxs)

        # weights: (M,k)
        w = 1.0 / (dists**power + eps)
        w = w / np.sum(w, axis=1, keepdims=True)

        # gather: (M,k,...) 然后加权求和
        gathered = source_values[idxs]  # numpy 会广播到 (M,k,...) 形式
        # 加权
        if gathered.ndim == 2:  # (M,k) -> scalar case
            return np.sum(w * gathered, axis=1)
        else:  # (M,k,d) vector case
            return np.sum(w[..., None] * gathered, axis=1)




    


    # --------------------------
    # (C) 第二项：严格对齐论文(69)的第二项，补上 G^{-T}
    # --------------------------
    def calculate_second_term_Control(self, Gi_matrices):
        """
        论文(69)第二项：
        (βI - v v^T) * (1/detG) * G^{-T} * (∂detG/∂M)^T
        用 logdet:
        g = (∂logdet/∂M)^T = (1/detG)*(∂detG/∂M)^T
        => 第二项 = (βI - v v^T) * (G^{-T} * g)
        """
        beta = self.beta
        det_Gi, Gi_inv = self.calculate_Gi_inverse(Gi_matrices)   # inv = G^{-1}

        # (N,3)  grad_logdet_M = ∂logdet/∂M
        grad_logdet_M = self.calculate_all_grad_logdet()

        I = np.eye(3)
        out = np.zeros((self.n_total, 3))

        for f in range(self.n_total):
            vi = self.velocities[f].reshape(3, 1)
            projector = beta * I - (vi @ vi.T)                    # (3,3)

            g = grad_logdet_M[f].reshape(3, 1)                    # (3,1)
            inner = Gi_inv[f].T @ g                               # G^{-T} g  -> (3,1)

            out[f] = (projector @ inner).flatten()

        return out

    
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
    
    def div_desired_velocity(self, positions):
        """计算期望速度场的散度
        散度公式:
        ∇·u_d = ∂u_dx/∂x + ∂u_dy/∂y + ∂u_dz/∂z
        """
        x = positions[:, 0]
        y = positions[:, 1]
        z = positions[:, 2]
        
        # 计算收缩/扩张因子
        x_rel = x - self.x0  # 相对于窗口的x位置
        
        atan_term = np.arctan(x_rel)
        exp_term = np.exp(-(x_rel**2) / 100.0)
        factor = 0.05 * atan_term * exp_term
        
        # ∂u_dx/∂x = 0 (恒定速度)
        dudx_dx = 0.0
        
        # ∂u_dy/∂y = factor
        dudy_dy = factor
        
        # ∂u_dz/∂z = factor
        dudz_dz = factor
        
        divergence = dudx_dx + dudy_dy + dudz_dz
        return divergence

    # --------------------------
    # (D) 第三项：把 rho_d(x_i), ∇rho_d(x_i) 做到“在真实位置”评估（按论文描述）
    # --------------------------
    def calculate_third_term_Control(self, Gi_matrices, desired_positions):
        """
        论文(69)第三项：
        det(G_i) * [ α ρ_d u_d + (βI - u_d u_d^T) ∇ρ_d^T - ρ_d (∇·u_d) u_d ]
        注意：ρ_d、∇ρ_d 是在空间点 x_i 处评估（论文实现里对 ρ_d 做了插值）。
        """
        alpha = self.alpha
        beta = self.beta

        # 真实系统 det(G_i)
        det_Gi = np.linalg.det(Gi_matrices)                      # (N,)

        # 在真实位置 x_i 处的 u_d 与 div(u_d)
        u_d = self.desired_velocity(self.positions)              # (N,3)
        div_u_d = self.div_desired_velocity(self.positions)      # (N,)

        # 先在 desired 队形的点上计算 rho_d 与 ∇_x rho_d（对齐(68)）
        rho_d_src, grad_rho_d_src = self._rho_and_grad_rho_x(desired_positions)

        # 再把 rho_d(x), ∇rho_d(x) 插值到真实位置 x_i（论文文字说明做了插值）
        rho_d = self._shepard_interpolate(self.positions, desired_positions, rho_d_src,
                                        k=self.k_neighbors if hasattr(self, "k_neighbors") else 20,
                                        power=2.0)
        grad_rho_d = self._shepard_interpolate(self.positions, desired_positions, grad_rho_d_src,
                                            k=self.k_neighbors if hasattr(self, "k_neighbors") else 20,
                                            power=2.0)        # (N,3)

        I = np.eye(3)
        out = np.zeros((self.n_total, 3))

        for f in range(self.n_total):
            v = u_d[f].reshape(3, 1)                            # (3,1)
            rho = rho_d[f]
            grad = grad_rho_d[f].reshape(3, 1)                  # (3,1)

            term1 = alpha * rho * v
            term2 = (beta * I - (v @ v.T)) @ grad
            term3 = -rho * div_u_d[f] * v

            out[f] = det_Gi[f] * (term1 + term2 + term3).flatten()

        return out
    
    def compute_control_inputs(self, desired_positions):
        """
        计算所有智能体的控制输入。

        参数:
            desired_positions (np.ndarray): (512, 3) 形状的数组，
                                            包含所有智能体的期望位置。
            beta (float): 控制参数 β。
            desired_positions (np.ndarray): (512, 3) 形状的数组，
                                            包含所有智能体的期望位置。
        返回:
            control_inputs (np.ndarray): (512, 3) 形状的数组，
                                          包含所有智能体的控制输入。
        """

        Gi_matrices = self._calculate_all_Gi()

        # [新增] 保存当前的 det(G_i) 用于调试
        # 如果下一步位置变为 NaN，我们可以查看这个值来判断是否是因为 det(G_i) 接近 0
        self.last_det_Gi = np.linalg.det(Gi_matrices)
        Wi_matrices = self._calculate_all_Wi()
        
        first_term = self.calculate_first_term_Control(Wi_matrices, Gi_matrices)
        second_term = self.calculate_second_term_Control(Gi_matrices)
        third_term = self.calculate_third_term_Control(Gi_matrices, desired_positions)

        control_inputs = first_term + second_term + third_term

        return control_inputs
    
    def real_sys_euler_integration_step(self, control_inputs, dt):
        """
        使用欧拉积分法更新所有智能体的位置和速度。

        参数:
            control_inputs (np.ndarray): (512, 3) 形状的数组，
                                          包含所有智能体的控制输入。
            dt (float): 时间步长。

        更新:
            位置和速度将就地更新。
        """
        # 更新速度
        self.velocities += control_inputs * dt

        # 更新位置
        self.positions += self.velocities * dt

        # 更新index_map_logical_to_flat



    def simulator_realsys(self):
        """
        执行仿真器的整个时间sim_time。
        """
        """运行完整仿真"""
        alpha = self.alpha
        beta = self.beta
        print("" + "="*70)
        print("开始仿真真实系统")
        print("="*70)
        current_time = self.t_start
        step = 0
        save_interval = 1  # 每10步保存一次

        # 1. 从期望位置模拟一个期望系统，记录期望系统的每一时刻的位置
        # 创建期望仿真器
        simulator_desired = DesiredSystemSimulator()
        simulator_desired.simulate()

        while current_time <= self.t_end:
            if step % save_interval == 0:
                self.time_history.append(current_time)
                self.position_history.append(self.positions.copy())
                self.velocity_history.append(self.velocities.copy())

                if not np.isfinite(self.positions).all():
                    bad = np.where(~np.isfinite(self.positions).all(axis=1))[0]
                    
                    print(f"\n!!! 仿真异常中止：检测到 {len(bad)} 个非有限位置(NaN/Inf)智能体 !!!")
                    print(f"异常智能体索引 (前10个): {bad[:10]}")
                    
                    # 输出错误位置个体在上一时刻的det(G_i)
                    if self.last_det_Gi is not None:
                        print("\n异常智能体在上一时刻的 det(G_i) (若接近0则导致力发散):")
                        bad_dets = self.last_det_Gi[bad]
                        
                        # 打印前10个详细信息
                        for i, idx in enumerate(bad[:10]):
                            print(f"  Agent {idx}: det(G_i) = {bad_dets[i]:.6e}")
                        
                        if len(bad) > 10:
                            print("  ...")
                            
                        print(f"  统计: Min={np.min(bad_dets):.6e}, Max={np.max(bad_dets):.6e}, Mean={np.mean(bad_dets):.6e}")

                    raise ValueError(f"positions 非有限值索引: {bad[:5]}")



                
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
            
            # 获取期望系统在当前时间的期望位置
            desired_positions = simulator_desired.position_history[step]
            # 2. 计算控制输入
            control_inputs = self.compute_control_inputs(desired_positions)
            # 3. 更新位置和速度
            self.real_sys_euler_integration_step(control_inputs, self.dt)
            if not np.isfinite(self.positions).all():
                bad = np.where(~np.isfinite(self.positions).all(axis=1))[0]
                
                print(f"\n!!! 仿真异常中止：检测到 {len(bad)} 个非有限位置(NaN/Inf)智能体 !!!")
                print(f"异常智能体索引 (前10个): {bad[:10]}")
                
                # 输出错误位置个体在上一时刻的det(G_i)
                if self.last_det_Gi is not None:
                    print("\n异常智能体在上一时刻的 det(G_i) (若接近0则导致力发散):")
                    bad_dets = self.last_det_Gi[bad]
                    
                    # 打印前10个详细信息
                    for i, idx in enumerate(bad[:10]):
                        print(f"  Agent {idx}: det(G_i) = {bad_dets[i]:.6e}")
                    
                    if len(bad) > 10:
                        print("  ...")
                        
                    print(f"  统计: Min={np.min(bad_dets):.6e}, Max={np.max(bad_dets):.6e}, Mean={np.mean(bad_dets):.6e}")

                raise ValueError(f"positions 非有限值索引: {bad[:5]}")
            
            current_time += self.dt
            step += 1

                
        print(f"真实系统仿真完成！总步数: {step}")
        print(f"保存快照数: {len(self.time_history)}")


# ============================================================================
# 可视化工具
# ============================================================================

class Visualizer:
    """可视化工具类"""
    
    def __init__(self, simulator):
        self.simulator = simulator
        self.fig = None
        self.axes = None
        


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
        fig.suptitle('无人机群穿越窗口过程（真实系统）', fontsize=16, fontweight='bold')
        
        for i, (idx, t) in enumerate(zip(snapshot_indices, actual_times)):
            ax = fig.add_subplot(2, 3, i + 1, projection='3d')
            
            pos = positions[idx]
            
            # 绘制无人机
            ax.scatter(pos[:, 0], pos[:, 1], pos[:, 2], 
                      c='red', s=20, alpha=0.6, edgecolors='navy')
            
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
        plt.savefig('realsys_snapshots_3d.png', dpi=150, bbox_inches='tight')
        print("3D快照图已保存: realsys_snapshots_3d.png")
        plt.show()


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
        


    def create_animation(self, filename='real_drone_swarm_animation.gif', fps=20):
        """创建动画"""
        print("\n正在创建动画...")
        
        times = np.array(self.simulator.time_history)
        positions = self.simulator.position_history
        
        # 每隔几帧取一个（加速动画）
        skip = max(1, len(times) // 200)
        times = times[::skip]
        positions = positions[::skip]
        
        fig = plt.figure(figsize=(12, 5))
        
        # 3D视图
        ax1 = fig.add_subplot(121, projection='3d')
        # 2D俯视图
        ax2 = fig.add_subplot(122)
        
        def update(frame):
            ax1.clear()
            ax2.clear()
            
            pos = positions[frame]
            t = times[frame]
            
            # 3D视图
            ax1.scatter(pos[:, 0], pos[:, 1], pos[:, 2], 
                       c='red', s=15, alpha=0.6, edgecolors='navy')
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
            
            # 2D俯视图（XY平面）
            ax2.scatter(pos[:, 0], pos[:, 1], c='red', s=15, alpha=0.6, edgecolors='navy')
            ax2.axvline(x=self.simulator.x0, color='r', linestyle='--', linewidth=2)
            ax2.add_patch(plt.Rectangle((self.simulator.x0 - 0.5, -self.simulator.window_width/2),
                                       1, self.simulator.window_width,
                                       fill=False, color='r', linewidth=2))
            ax2.set_xlabel('X (m)')
            ax2.set_ylabel('Y (m)')
            ax2.set_title(f'俯视图 (t={t:.2f}s)', fontweight='bold')
            ax2.set_xlim(-30, 25)
            ax2.set_ylim(-8, 8)
            ax2.set_aspect('equal')
            ax2.grid(True, alpha=0.3)
            
            return ax1, ax2
        
        anim = FuncAnimation(fig, update, frames=len(times), 
                           interval=1000/fps, blit=False)
        
        # 保存动画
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
    print("*" + "  真实系统数值模拟：8×8×8无人机立方体穿越窗口".center(66) + "  *")
    print("*" + " "*68 + "*")
    print("*"*70)

    # 创建仿真器
    simulator = RealSystemSimulator()

    # 运行仿真
    # simulator.simulator_realsys()

    
    # 运行仿真 (添加异常捕获机制)
    try:
        simulator.simulator_realsys()
    except ValueError as e:
        print("\n" + "!"*70)
        print(f"捕获到仿真异常: {e}")
        print("仿真已提前终止。")
        print(f"已收集数据点数量: {len(simulator.time_history)}")
        print("正在尝试使用目前已收集的数据进行可视化...")
        print("!"*70 + "\n")
    except KeyboardInterrupt:
        print("\n" + "!"*70)
        print("用户手动停止仿真。")
        print("正在尝试使用目前已收集的数据进行可视化...")
        print("!"*70 + "\n")

    # 可视化结果

    if len(simulator.time_history) == 0:
        print("错误：没有收集到任何仿真数据，无法进行可视化。")
        return
    visualizer = Visualizer(simulator)

    # 绘制3D快照
    print("" + "="*70)
    print("绘制3D快照...")
    print("="*70)
    
    max_time = simulator.time_history[-1]
    valid_snapshots = [t for t in [0, 1, 5, 20, 30, 45] if t <= max_time]
    # 如果没有符合的时间点，至少画个最后的
    if not valid_snapshots:
        valid_snapshots = [max_time]
    elif valid_snapshots[-1] < max_time:
        valid_snapshots.append(max_time)
        
    visualizer.plot_snapshots_3d(snapshot_times=valid_snapshots)
    
    
    # 创建动画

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

    if create_anim == 'y':
        print("  - drone_swarm_animation.gif    (动画)")
    print()


if __name__ == "__main__":
    main()