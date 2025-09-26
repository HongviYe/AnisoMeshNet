import numpy as np
import torch
import vtk
from vtk.util.numpy_support import numpy_to_vtk
import triangle as tr
import time
import torch.nn.functional as F

# 从训练脚本的模块中导入配置和PINN类定义
from config import *
from utils import PINN

# ==============================================================================
#  常量和配置
# ==============================================================================
MESH_MAX_TRI_AREA = 0.0005
OUTPUT_VTK_FILE = "output/predicted_field_mesh.vtp"
# 【新增】定义评估时的批大小，根据你的GPU显存调整。
# 6GB显存可以从 8192 或 16384 开始尝试。如果仍然OOM，就减小它。
EVALUATION_BATCH_SIZE = 8192 

# ==============================================================================
#  辅助函数 (从 train_model.py 复制并稍作修改)
# ==============================================================================

# find_k_closest_projections_and_interpolate_normals 函数保持不变...
def find_k_closest_projections_and_interpolate_normals(points, segments_points, segments_indices, vertex_normals, k):
    """
    ### 从 train_model.py 复制 ###
    为一批点计算它们到一组线段的 k 个最近投影点，并为每个投影点插值计算法向量。
    """
    print(f"    - 正在为所有网格点计算到内边界的 k={k} 个最近邻居...")
    start_time = time.time()

    N = points.shape[0]
    M = segments_points.shape[0]

    p = points[:, np.newaxis, :]
    seg_starts = segments_points[:, 0, :]
    seg_ends = segments_points[:, 1, :]

    vec_ap = p - seg_starts
    vec_ab = seg_ends - seg_starts
    
    t = np.einsum('nmj,mj->nm', vec_ap, vec_ab) / np.sum(vec_ab**2, axis=1)
    t_clamped = np.clip(t, 0, 1)

    closest_points_on_segs = seg_starts + t_clamped[:, :, np.newaxis] * vec_ab
    dist_sq = np.sum((p - closest_points_on_segs)**2, axis=2)

    if k > M:
        k = M
    k_indices = np.argpartition(dist_sq, k, axis=1)[:, :k]

    k_distances_sq = np.take_along_axis(dist_sq, k_indices, axis=1)
    k_distances = np.sqrt(k_distances_sq)
    
    sorted_order = np.argsort(k_distances, axis=1)
    k_distances = np.take_along_axis(k_distances, sorted_order, axis=1)
    k_indices = np.take_along_axis(k_indices, sorted_order, axis=1)

    k_t_clamped = np.take_along_axis(t_clamped, k_indices, axis=1)

    k_seg_indices = segments_indices[k_indices]
    
    normals_start = vertex_normals[k_seg_indices[:, :, 0]]
    normals_end = vertex_normals[k_seg_indices[:, :, 1]]

    k_interpolated_normals = ((1 - k_t_clamped)[..., np.newaxis] * normals_start +
                              k_t_clamped[..., np.newaxis] * normals_end)
    
    norm = np.linalg.norm(k_interpolated_normals, axis=2, keepdims=True)
    k_interpolated_normals /= np.where(norm == 0, 1, norm)

    print(f"    - k-近邻计算完成，耗时 {time.time() - start_time:.2f} 秒。")
    return k_distances, k_interpolated_normals

# compute_per_point_physics_loss 函数保持不变，它只处理一个批次...
def compute_per_point_physics_loss(u_hat, points_xy):
    """
    计算每个点的物理损失（拉普拉斯算子残差的平方），而不是整个批次的平均值。
    """
    per_point_loss = torch.zeros(u_hat.shape[0], device=u_hat.device)
    for i in range(u_hat.shape[1]): # 遍历 u_hat 的 x 和 y 分量
        grad_u_i = torch.autograd.grad(u_hat[:, i], points_xy, torch.ones_like(u_hat[:, i]), create_graph=True)[0]
        laplacian_u_xx = torch.autograd.grad(grad_u_i[:, 0], points_xy, torch.ones_like(grad_u_i[:, 0]), create_graph=True)[0][:, 0]
        laplacian_u_yy = torch.autograd.grad(grad_u_i[:, 1], points_xy, torch.ones_like(grad_u_i[:, 1]), create_graph=True)[0][:, 1]
        per_point_loss += (laplacian_u_xx + laplacian_u_yy)**2
    return per_point_loss

# write_polydata_to_vtp 函数保持不变...
def write_polydata_to_vtp(filename, points, triangles, point_data_dict):
    """
    将网格和点数据写入 VTP 文件。
    """
    print(f"--- 正在将结果写入VTK文件: {filename} ---")
    polydata = vtk.vtkPolyData()

    points_3d = np.hstack([points, np.zeros((points.shape[0], 1))])
    vtk_points = vtk.vtkPoints()
    vtk_points.SetData(numpy_to_vtk(points_3d, deep=True))
    polydata.SetPoints(vtk_points)

    vtk_triangles = vtk.vtkCellArray()
    for tri in triangles:
        triangle = vtk.vtkTriangle()
        triangle.GetPointIds().SetId(0, tri[0])
        triangle.GetPointIds().SetId(1, tri[1])
        triangle.GetPointIds().SetId(2, tri[2])
        vtk_triangles.InsertNextCell(triangle)
    polydata.SetPolys(vtk_triangles)

    for name, data in point_data_dict.items():
        data_np = np.ascontiguousarray(data)
        if data_np.ndim == 2 and data_np.shape[1] > 1:
            data_np = np.hstack([data_np, np.zeros((data_np.shape[0], 1))])
        
        vtk_array = numpy_to_vtk(data_np, deep=True)
        vtk_array.SetName(name)
        polydata.GetPointData().AddArray(vtk_array)
        print(f"  - 已添加点数据: '{name}' (shape: {data.shape})")

    writer = vtk.vtkXMLPolyDataWriter()
    writer.SetFileName(filename)
    writer.SetInputData(polydata)
    writer.Write()
    print("--- VTK文件写入完成 ---\n")

# ==============================================================================
#  主执行流程
# ==============================================================================
if __name__ == "__main__":
    print(f"Using device: {DEVICE}")

    try:
        # --- 步骤 1 和 2 保持不变 ---
        print("\n--- 步骤 1: 加载模型和几何数据 ---")
        geom_data = np.load(GEOMETRY_SAVE_PATH)
        all_points = geom_data['all_points']
        all_vertex_normals = geom_data['all_vertex_normals']
        inner_segments = geom_data['inner_segments']
        outer_segments = geom_data['outer_segments']
        print(f"  - 从 '{GEOMETRY_SAVE_PATH}' 加载了几何数据。")

        pinn_model = PINN(PINN_CONFIG['network_layers']).to(DEVICE)
        pinn_model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=DEVICE))
        pinn_model.eval()
        print(f"  - 从 '{MODEL_SAVE_PATH}' 加载了训练好的模型。")

        print("\n--- 步骤 2: 生成高质量的三角网格 ---")
        all_segments = np.vstack([outer_segments, inner_segments])
        A = {'vertices': all_points, 'segments': all_segments}
        num_outer_pts = len(geom_data['outer_boundary_points'])
        inner_points = all_points[num_outer_pts:]
        if len(inner_points) > 0:
            hole_center = np.mean(inner_points, axis=0)
            A['holes'] = [hole_center]
            print(f"    - 已设置内孔中心于 {hole_center}")

        opts = f'pq30a{MESH_MAX_TRI_AREA:.6f}D'
        print(f"    - 调用 triangle.triangulate() with opts='{opts}'...")
        B = tr.triangulate(A, opts=opts)
        
        mesh_points = B['vertices'].astype(np.float32)
        mesh_triangles = B['triangles']
        print(f"  - 网格生成完毕: {len(mesh_points)} 个点, {len(mesh_triangles)} 个三角形。")

        # --- 步骤 3: 【重大修改】分批次评估模型 ---
        print(f"\n--- 步骤 3: 在所有网格点上分批评估神经网络 (批大小: {EVALUATION_BATCH_SIZE}) ---")
        
        # k-NN计算通常可以在CPU上一次性完成，内存占用不大
        inner_segments_points = all_points[inner_segments]
        k_distances, k_interpolated_normals = find_k_closest_projections_and_interpolate_normals(
            mesh_points, 
            inner_segments_points, 
            inner_segments, 
            all_vertex_normals,
            k=PINN_CONFIG.get('k_neighbors', 5)
        )

        # 准备所有数据的 tensors
        all_p_mesh_xy = torch.tensor(mesh_points, dtype=torch.float32)
        all_distances_k = torch.tensor(k_distances, dtype=torch.float32)
        all_normals_k = torch.tensor(k_interpolated_normals, dtype=torch.float32)
        
        # 初始化用于存储结果的列表
        all_u_hat = []
        all_u_bc_avg = []
        all_d_avg = []
        all_physics_loss = []
        
        num_points = len(mesh_points)
        num_batches = (num_points + EVALUATION_BATCH_SIZE - 1) // EVALUATION_BATCH_SIZE

        for i in range(num_batches):
            start_idx = i * EVALUATION_BATCH_SIZE
            end_idx = min((i + 1) * EVALUATION_BATCH_SIZE, num_points)
            print(f"  - 正在处理批次 {i+1}/{num_batches} (点 {start_idx} 到 {end_idx})...")

            # 获取当前批次的数据并移至设备
            batch_p_mesh_xy = all_p_mesh_xy[start_idx:end_idx].to(DEVICE).requires_grad_(True)
            batch_distances_k = all_distances_k[start_idx:end_idx].to(DEVICE)
            batch_normals_k = all_normals_k[start_idx:end_idx].to(DEVICE)

            # 前向传播计算 u_hat (需要梯度)
            temperature = PINN_CONFIG.get('weighting_temperature', 0.01)
            weights = F.softmax(-batch_distances_k / temperature, dim=1)
            
            d_avg = torch.sum(weights * batch_distances_k, dim=1, keepdim=True)
            u_bc_avg = torch.sum(weights.unsqueeze(-1) * batch_normals_k, dim=1)

            p_mesh_augmented = torch.cat([batch_p_mesh_xy, d_avg], dim=1)
            network_output = pinn_model(p_mesh_augmented)
            
            f_d = 100 * (1.0 - torch.exp(-10 * d_avg))
            u_hat = u_bc_avg + f_d * network_output
            
            # 计算物理损失 (需要梯度)
            physics_loss = compute_per_point_physics_loss(u_hat, batch_p_mesh_xy)
            
            # 将结果移回CPU并存储
            all_u_hat.append(u_hat.detach().cpu())
            all_u_bc_avg.append(u_bc_avg.detach().cpu())
            all_d_avg.append(d_avg.detach().cpu())
            all_physics_loss.append(physics_loss.detach().cpu())

        print("  - 所有批次处理完成。")
        
        # 将列表中的结果拼接成完整的张量
        final_u_hat = torch.cat(all_u_hat, dim=0)
        final_u_bc_avg = torch.cat(all_u_bc_avg, dim=0)
        final_d_avg = torch.cat(all_d_avg, dim=0)
        final_physics_loss = torch.cat(all_physics_loss, dim=0)
        
        # 计算场差异 (现在可以在CPU上完成)
        final_field_difference = torch.linalg.norm(final_u_hat - final_u_bc_avg, dim=1)

        # --- 步骤 4: 准备数据并写入VTK文件 ---
        print("\n--- 步骤 4: 准备数据并写入VTK文件 ---")
        
        point_data = {
            "Predicted_Field": final_u_hat.numpy(),
            "Weighted_Boundary_Normal": final_u_bc_avg.numpy(),
            "Field_Difference": final_field_difference.numpy(),
            "Physics_Loss": final_physics_loss.numpy(),
            "Weighted_Distance": final_d_avg.numpy().flatten()
        }
        
        write_polydata_to_vtp(OUTPUT_VTK_FILE, mesh_points, mesh_triangles, point_data)

        print(f"\n成功! 已生成网格并评估了场。")
        print(f"结果已保存到 '{OUTPUT_VTK_FILE}'。您可以使用 ParaView 打开此文件进行可视化。")

    except FileNotFoundError as e:
        print(f"\n错误: 文件未找到 - {e}")
        print("请确保 'train_model.py' 已成功运行，并生成了所需的模型和几何文件。")
    except Exception as e:
        import traceback
        print(f"\n发生意外错误: {e}")
        traceback.print_exc()

