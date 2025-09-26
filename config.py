# config.py

import torch

# ==============================================================================
#  文件路径配置
# ==============================================================================
# 输入文件
INPUT_STL_FILE = "NACA2412"
OUTER_BOUNDARY_OFFSET = 0.22
# 训练阶段的输出文件
MODEL_SAVE_PATH = "pinn_potential_field.pth"
GEOMETRY_SAVE_PATH = "geometry_for_meshing.npz" # 用于存储归一化数据
BOUNDARY_CONDITIONS_VIZ_FILE = "output_2d_boundary_conditions.vtk"

# 网格生成阶段的输出文件
BASE_SURFACE_VECTORS_FILE = "output_2d_pinn_base_vectors.vtk"
FINAL_COMBINED_MESH_FILE = "output_2d_combined_mesh.vtk"
TRIANGLE_INPUT_DEBUG_FILE = "output/debug_triangle_input.vtk" # <-- ADD THIS LINE
BOUNDARY_LAYER_FACET_FILE = 'output/boundary_layer.facet'

# 新增的可视化文件
FINAL_VECTOR_FIELD_VTK = 'output/field_final_u_hat.vtk'
INTERPOLATED_NORMAL_FIELD_VTK = 'output/field_interpolated_normals.vtk'
NETWORK_OUTPUT_FIELD_VTK = 'output/field_network_output.vtk'
# ==============================================================================
#  几何与域配置
# ==============================================================================
OUTER_SQUARE_HALF_SIDE = 12.0
OUTER_SQUARE_POINTS_PER_SIDE = 5
OUTPUT_DIR = "output"
# ==============================================================================
#  PINN 模型与训练配置
# ==============================================================================
PINN_CONFIG = {
    'network_layers': [3, 64, 128, 128, 64, 2],
    'learning_rate': 1e-3,
    'epochs': 30000,
    'num_domain_points': 8192,
    'loss_weights': {
        'bc_surface': 20,
        'segment_normal_direction': 5,
        'bc_magnitude': 20,  
        'physics': 5,
         'k_neighbors': 4,                   # 用于加权的最近邻居数量
    'weighting_temperature': 0.01       # Softmax温度参数，控制权重分布的锐度
                                        # 值越小，权重越集中在最近的点上
                                        # 值越大，权重分布越平滑
    },
    'k_neighbors': 4,                   # 用于加权的最近邻居数量
    'rbf_gamma': 100.0,          # RBF 核的参数。值越大，权重衰减越快，影响范围越局部。
                                 # 可以尝试 10.0, 50.0, 100.0, 500.0 等值。
    'outer_bc_weight': 0.1,     # 外边界损失的权重。如果远场效果不佳，可以增大此值。
                                 # 可以尝试 1.0, 10.0, 100.0 等。
    'inner_angle_weight': 10000,     # 内边界损失的权重。如果近场效果不佳，可以增大此值。
    'outer_angle_weight': 1000,     # 内边界损失的权重。如果近场效果不佳，可以增大此值。
}

# ==============================================================================
#  边界层网格生成配置
# ==============================================================================
# In your config.py
MESH_GENERATION_CONFIG = {
    'num_layers': 23,
    'first_layer_thickness': 0.002,
    'growth_rate': 1.15,
    'num_layers_to_retreat': 1  # <--- Add this line to retreat 3 layers
}


# ==============================================================================
#  设备配置
# ==============================================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
