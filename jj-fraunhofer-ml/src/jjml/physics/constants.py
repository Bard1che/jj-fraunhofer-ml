"""物理常数与全局默认值（SI 单位）。所有模块统一从这里引用。"""

PHI0 = 2.067833848e-15   # Wb，磁通量子 h/2e
K_B = 1.380649e-23       # J/K，玻尔兹曼常数（SI 定义值）
MU0 = 1.25663706212e-06  # H/m，真空磁导率（CODATA 2018；适用域判据 Λ/ℓ/λ_J 用）
D_EFF_DEFAULT = 1.0e-7   # m，v1 固定磁有效厚度（W 与 d_eff 简并，见 PLAN_v2.md §0.2）

# 形状类别编号（写入 HDF5 meta/shape_id）
SHAPE_IDS = {"rect": 0, "ellipse": 1, "diamond": 2, "trapezoid": 3}
SHAPE_NAMES = {v: k for k, v in SHAPE_IDS.items()}

# 网格默认值（与 configs/forward_v1.yaml 保持一致）
U_MIN, U_MAX, N_U = -8.0, 8.0, 257
N_RHO = 64
