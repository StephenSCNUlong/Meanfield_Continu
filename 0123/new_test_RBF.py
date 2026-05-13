import numpy as np
from scipy.interpolate import LinearNDInterpolator

# ========================================================================================================
# 真实系统的数值模拟
# ========================================================================================================

class RealSystemSimulator():
    r"""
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

    def _RBF_interp(self, query_points, source_points, source_values, k=40, kernel='thin_plate_spline'):
        r"""
        Use local radial basis function (RBF) interpolation

        Args:
            k (int): Local neighborhood size. RBF recommends k>=30 to ensure the stability of local surface fitting (the original IDW used k=20, which may be insufficient).
            kernel (str): 'thin_plate_stpline' (r ^ 2 log r) is the most universal choice and does not require manual adjustment of the epsilon parameter.

        """

        from scipy.interpolate import RBFInterpolator, LinearNDInterpolator

        # RBFInterpolator requires the shape of the value array to be (N, Features), i.e. (N, 1) instead of (N,)
        is_1d_input = (source_values.ndim == 1)
        if is_1d_input:
            y = source_values[:, None]
        else:
            y = source_values

        try:
            # Core algorithm: Local RBF interpolation
            # Neighbors=k: Automatically construct KDTree and solve linear equations only for the nearest k points, greatly improving computational speed
            # Smoothing=0: Force through all sample points (hard interpolation)
            interp = RBFInterpolator(source_points, y, neighbors=k, kernel=kernel, smoothing=0.0)

            result = interp(query_points)

            if is_1d_input:
                return result.ravel()
            return result

        except np.linalg.LinAlgError:
            # Fault tolerant processing: If the collinearity of local points leads to matrix singularity, backtrack to simple linear interpolation or nearest neighbor
            print("Warning: RBF Singular matrix detected, fallback to LinearND.")
            try:
                linear_interp = LinearNDInterpolator(source_points, source_values, fill_value=0.0)
                return linear_interp(query_points)
            except:
                # Use nearest neighbor as last resort
                print("Warning: LinearNDInterpolator failed, fallback to NearestND.")
                from scipy.interpolate import NearestNDInterpolator
                nearest = NearestNDInterpolator(source_points, source_values)
                return nearest(query_points)
