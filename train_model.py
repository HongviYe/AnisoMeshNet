# train_model.py

import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk
import time
import torch
import torch.nn.functional as F
import triangle as tr
import matplotlib.pyplot as plt # 新增导入

# 从本地模块导入
from config import *
from utils import *

# ==============================================================================
#  辅助函数
# ==============================================================================

import numpy as np

# --- 辅助函数：几何计算 ---

def _orientation(p, q, r):
    """
    查找三个有序点 (p, q, r) 的方向。
    返回:
        0 --> p, q 和 r 共线
        1 --> 顺时针
        2 --> 逆时针
    """
    val = (q[1] - p[1]) * (r[0] - q[0]) - \
          (q[0] - p[0]) * (r[1] - q[1])
    if abs(val) < 1e-9: return 0  # 共线
    return 1 if val > 0 else 2  # 顺时针或逆时针

def _on_segment(p, q, r):
    """
    给定三点 p, q, r 共线，检查点 q 是否在线段 'pr' 上。
    """
    return (q[0] <= max(p[0], r[0]) and q[0] >= min(p[0], r[0]) and
            q[1] <= max(p[1], r[1]) and q[1] >= min(p[1], r[1]))

def _line_segment_intersection(p1, q1, p2, q2):
    """
    检查线段 'p1q1' 和 'p2q2' 是否相交。
    """
    o1 = _orientation(p1, q1, p2)
    o2 = _orientation(p1, q1, q2)
    o3 = _orientation(p2, q2, p1)
    o4 = _orientation(p2, q2, q1)

    # 一般情况: 两条线段在不同方向上相互跨越
    if o1 != o2 and o3 != o4:
        return True

    # 特殊情况: 共线且重叠
    if o1 == 0 and _on_segment(p1, p2, q1): return True
    if o2 == 0 and _on_segment(p1, q2, q1): return True
    if o3 == 0 and _on_segment(p2, p1, q2): return True
    if o4 == 0 and _on_segment(p2, q1, q2): return True

    return False

def _find_self_intersections(points):
    """
    检查一个多边形（由点列表定义）是否存在自相交。
    返回一个**，其中包含所有参与相交线段的顶点的索引。
    """
    num_points = len(points)
    intersecting_indices = set()

    for i in range(num_points):
        p1 = points[i]
        q1 = points[(i + 1) % num_points]
        
        # 仅需检查 i 之后的线段，避免重复计算
        for j in range(i + 2, num_points):
            # 排除相邻线段的检查 (i 和 i+1, i 和 i-1)
            # (i, i+1) 与 (i+1, i+2) 是相邻的，不应视为相交
            # (i, i+1) 与 (n-1, 0) 在 i=0 时是相邻的
            if (i == 0 and j == num_points - 1):
                continue

            p2 = points[j]
            q2 = points[(j + 1) % num_points]

            if _line_segment_intersection(p1, q1, p2, q2):
                # 如果相交，将构成这两条线段的四个顶点索引都加入**
                intersecting_indices.add(i)
                intersecting_indices.add((i + 1) % num_points)
                intersecting_indices.add(j)
                intersecting_indices.add((j + 1) % num_points)
                
    return intersecting_indices


# --- 主功能函数 (已更新) ---

def create_offset_boundary(inner_points, 
                           offset_distance, 
                           smoothing_iterations=30, 
                           smoothing_factor=0.5,
                           max_correction_iterations=200,
                           correction_factor=0.8,
                           offset_smoothing_iterations=2,
                           offset_smoothing_factor=0.5):
    """
    ### 最终增强版 (带法线平滑、自相交修正、偏移距离平滑) ###
    根据内边界点生成外边界，并迭代修正自相交问题。

    Args:
        inner_points (np.array): Shape (N, 2)，闭合内环的顶点坐标 (CW)。
        offset_distance (float): 初始向外偏移的距离。
        smoothing_iterations (int): 法线平滑的迭代次数。
        smoothing_factor (float): 法线平滑因子。
        max_correction_iterations (int): 修正自相交的最大迭代次数。
        correction_factor (float): 修正时，对相交点偏移距离的缩减系数。
        offset_smoothing_iterations (int): 每次修正后，对偏移距离数组的平滑次数。
        offset_smoothing_factor (float): 偏移距离平滑的因子。

    Returns:
        np.array: Shape (N, 2)，生成的、经过修正的外边界顶点坐标。
    """
    print(f"--- 正在生成偏移距离为 {offset_distance} 的外边界 (带所有平滑和修正) ---")
    num_points = len(inner_points)
    if num_points < 3:
        raise ValueError("内边界的点数必须至少为3。")

    # --- 步骤 1: 计算初始顶点法线 (不变) ---
    print("  - 步骤 1/4: 计算初始顶点法线...")
    raw_normals = np.zeros_like(inner_points, dtype=float)
    for i in range(num_points):
        p_prev = inner_points[(i - 1 + num_points) % num_points]
        p_curr = inner_points[i]
        p_next = inner_points[(i + 1) % num_points]
        tangent_prev = p_curr - p_prev
        tangent_next = p_next - p_curr
        normal_prev = np.array([tangent_prev[1], -tangent_prev[0]])
        normal_next = np.array([tangent_next[1], -tangent_next[0]])
        norm_p = np.linalg.norm(normal_prev)
        if norm_p > 1e-9: normal_prev /= norm_p
        norm_n = np.linalg.norm(normal_next)
        if norm_n > 1e-9: normal_next /= norm_n
        vertex_normal = -normal_prev - normal_next
        final_norm = np.linalg.norm(vertex_normal)
        if final_norm > 1e-9:
            vertex_normal /= final_norm
        else:
            vertex_normal = normal_prev
        raw_normals[i] = vertex_normal

    # --- 步骤 2: 迭代平滑顶点法线 (不变) ---
    if smoothing_iterations > 0 and smoothing_factor > 0:
        print(f"  - 步骤 2/4: 进行 {smoothing_iterations} 次法线平滑...")
        # (代码与之前版本相同，为简洁省略)
        smoothed_normals = raw_normals.copy()
        for _ in range(smoothing_iterations):
            next_smoothed_normals = np.zeros_like(smoothed_normals)
            for i in range(num_points):
                prev_n = smoothed_normals[(i - 1 + num_points) % num_points]
                curr_n = smoothed_normals[i]
                next_n = smoothed_normals[(i + 1) % num_points]
                avg_n = (prev_n + next_n) * 0.5
                new_n = ((1 - smoothing_factor) * curr_n + smoothing_factor * avg_n)
                norm_val = np.linalg.norm(new_n)
                if norm_val > 1e-9: new_n /= norm_val
                next_smoothed_normals[i] = new_n
            smoothed_normals = next_smoothed_normals
        final_normals = smoothed_normals
    else:
        print("  - 步骤 2/4: 跳过法线平滑。")
        final_normals = raw_normals

    # --- 步骤 3 & 4: 迭代生成偏移、修正自相交并平滑偏移距离 ---
    print(f"  - 步骤 3/4: 开始迭代生成与修正外边界 (最多 {max_correction_iterations} 次)...")
    per_point_offsets = np.full(num_points, offset_distance, dtype=float)
    outer_points = np.zeros_like(inner_points, dtype=float)

    for i in range(max_correction_iterations):
        print(f"    - 修正迭代 {i + 1}/{max_correction_iterations}:")
        
        outer_points = inner_points + per_point_offsets[:, np.newaxis] * final_normals
        intersecting_indices = _find_self_intersections(outer_points)

        if not intersecting_indices:
            print("    - 检测通过：未发现自相交。修正完成！")
            break
        
        print(f"    - 检测到自相交！正在修正 {len(intersecting_indices)} 个相关顶点...")
        for idx in intersecting_indices:
            per_point_offsets[idx] *= correction_factor

        # ### 新增步骤：对偏移距离数组进行拉普拉斯平滑 ###
        if offset_smoothing_iterations > 0 and offset_smoothing_factor > 0:
            print(f"      - 对偏移距离进行 {offset_smoothing_iterations} 次平滑 (因子={offset_smoothing_factor})...")
            
            # 暂存当前偏移值，用于平滑计算
            current_offsets = per_point_offsets.copy()
            
            for _ in range(offset_smoothing_iterations):
                # 使用上一次迭代的完整结果进行计算
                next_smoothed_offsets = np.zeros_like(current_offsets)
                for j in range(num_points):
                    prev_offset = current_offsets[(j - 1 + num_points) % num_points]
                    curr_offset = current_offsets[j]
                    next_offset = current_offsets[(j + 1) % num_points]
                    
                    neighbor_avg = (prev_offset + next_offset) * 0.5
                    
                    new_offset = ((1 - offset_smoothing_factor) * curr_offset + 
                                  offset_smoothing_factor * neighbor_avg)
                    
                    next_smoothed_offsets[j] = new_offset
                
                # 更新为本次平滑后的结果，用于下一次平滑迭代
                current_offsets = next_smoothed_offsets
            
            # 将最终平滑结果应用回主偏移数组
            per_point_offsets = current_offsets

    else:
        print(f"  - 警告: 达到最大修正迭代次数 ({max_correction_iterations})，仍可能存在自相交。")

    print("--- 外边界生成完毕 ---\n")
    return outer_points





def find_k_closest_projections_and_interpolate_normals(points, segments_points, segments_indices, vertex_normals, k):
    """
    ### 原始函数 (未改动) ###
    """
    # ... (此函数代码与您提供的版本完全一致，此处省略)
    # --- Step 1: Original calculations to find k closest projections and normals ---
    N = points.shape[0]
    M = segments_points.shape[0]

    p = points[:, np.newaxis, :]          # (N, 1, 2)
    seg_starts = segments_points[:, 0, :] # (M, 2)
    seg_ends = segments_points[:, 1, :]   # (M, 2)

    vec_ap = p - seg_starts               # (N, M, 2)
    vec_ab = seg_ends - seg_starts        # (M, 2)
    
    # Add a small epsilon to prevent division by zero for zero-length segments
    vec_ab_sq_sum = np.sum(vec_ab**2, axis=1)
    vec_ab_sq_sum[vec_ab_sq_sum == 0] = 1e-12
    t = np.einsum('nmj,mj->nm', vec_ap, vec_ab) / vec_ab_sq_sum

    t_clamped = np.clip(t, 0, 1)          # (N, M)

    closest_points_on_segs = seg_starts + t_clamped[:, :, np.newaxis] * vec_ab # (N, M, 2)
    dist_sq = np.sum((p - closest_points_on_segs)**2, axis=2) # (N, M)

    if k > M:
        k = M
    
    # Find the k closest segments efficiently using argpartition
    k_indices = np.argpartition(dist_sq, k, axis=1)[:, :k] # (N, k)
    
    # Get the distances and interpolation parameters for these k segments
    k_distances_sq = np.take_along_axis(dist_sq, k_indices, axis=1)
    k_distances = np.sqrt(k_distances_sq)
    
    # Sort the k results to have them in order of distance
    sorted_order = np.argsort(k_distances, axis=1)
    k_distances = np.take_along_axis(k_distances, sorted_order, axis=1)
    k_indices = np.take_along_axis(k_indices, sorted_order, axis=1)
    
    # Get the corresponding interpolation parameters and segment indices
    k_t_clamped = np.take_along_axis(t_clamped, k_indices, axis=1)
    k_seg_indices = segments_indices[k_indices]

    # Interpolate normals for the k closest projections
    normals_start = vertex_normals[k_seg_indices[:, :, 0]]
    normals_end = vertex_normals[k_seg_indices[:, :, 1]]
    
    k_interpolated_normals = ((1 - k_t_clamped)[..., np.newaxis] * normals_start + 
                              k_t_clamped[..., np.newaxis] * normals_end)
    
    # Normalize the interpolated normals
    norm = np.linalg.norm(k_interpolated_normals, axis=2, keepdims=True)
    k_interpolated_normals /= np.where(norm == 0, 1, norm)

    # --- Step 2: NEW - Calculate the modification coefficient ---
    
    # Handle the edge case where k < 2, as cosine similarity between pairs is not meaningful.
    if k < 2:
        # Default to 1.0, so the geometric factor has no effect.
        min_cos_vals = np.ones(N) 
    else:
        # For each point, compute the (k, k) matrix of dot products (cosine similarities)
        # between its k associated normals.
        # einsum 'nik,njk->nij' computes dot products between all pairs of k vectors for each of N points.
        cos_sim_matrices = np.einsum('nik,njk->nij', k_interpolated_normals, k_interpolated_normals) # Shape: (N, k, k)
        
        # To find the minimum OFF-diagonal value, we can set the diagonal (dot product of a
        # vector with itself, which is always 1) to a very large number.
        # We use advanced indexing to set the diagonals for all N matrices at once.
        cos_sim_matrices[:, np.arange(k), np.arange(k)] = np.inf
        
        # Now, find the minimum value in each (k, k) matrix.
        min_cos_vals = np.min(cos_sim_matrices, axis=(1, 2)) # Shape: (N,)

    # --- Step 3: NEW - Apply the modifications to the distances ---
    
    # Reshape min_cos_vals to (N, 1) for broadcasting with k_distances (N, k)
    min_cos_vals_reshaped = min_cos_vals.reshape(-1, 1)
    
    # Calculate the geometry-dependent coefficient
    geometry_coefficient = 2 *  min_cos_vals_reshaped
    
    # ============================ [ THE FIX ] ============================
    # Calculate the scaling factor
    scaling_factor = 3 - geometry_coefficient
    # Ensure the scaling factor is never negative to prevent numerical instability
    modified_distances = k_distances * np.maximum(0, scaling_factor)
    #print(scaling_factor)
    # =====================================================================
    
    return modified_distances, k_interpolated_normals


def visualize_boundary_normals(points_2d, boundary_data, output_filename):
    """
    ### 原始函数 (未改动) ###
    """
    # ... (此函数代码与您提供的版本完全一致，此处省略)
    print(f"--- 可视化边界条件(顶点和线段)并保存到 {output_filename} ---")
    points_3d = np.hstack([points_2d, np.zeros((points_2d.shape[0], 1))])
    
    polydata = vtk.vtkPolyData()
    vtk_points = vtk.vtkPoints()
    vtk_points.SetData(numpy_to_vtk(points_3d, deep=True))
    polydata.SetPoints(vtk_points)
    
    segments = boundary_data['segments']
    vtk_lines = vtk.vtkCellArray()
    for seg in segments:
        line = vtk.vtkLine()
        line.GetPointIds().SetId(0, seg[0])
        line.GetPointIds().SetId(1, seg[1])
        vtk_lines.InsertNextCell(line)
    polydata.SetLines(vtk_lines)
    
    vertex_normals_2d = boundary_data['vertex_normals']
    vertex_normals_3d = np.hstack([vertex_normals_2d, np.zeros((vertex_normals_2d.shape[0], 1))])
    bc_vector_array = numpy_to_vtk(vertex_normals_3d, deep=True)
    bc_vector_array.SetName("Target_Vertex_Normals")
    polydata.GetPointData().SetVectors(bc_vector_array)
    print("  - 已添加顶点法向量 (Point Data)。")

    if 'segment_normals' in boundary_data:
        segment_normals_2d = boundary_data['segment_normals']
        if len(segment_normals_2d) == polydata.GetNumberOfCells():
            segment_normals_3d = np.hstack([segment_normals_2d, np.zeros((segment_normals_2d.shape[0], 1))])
            seg_vector_array = numpy_to_vtk(segment_normals_3d, deep=True)
            seg_vector_array.SetName("Target_Segment_Normals")
            polydata.GetCellData().SetVectors(seg_vector_array)
            print("  - 已添加线段法向量 (Cell Data)。")
        else:
            print(f"  - 警告: 线段法向量数量 ({len(segment_normals_2d)}) 与单元数量 ({polydata.GetNumberOfCells()}) 不匹配。")

    writer = vtk.vtkPolyDataWriter()
    writer.SetFileName(output_filename)
    writer.SetInputData(polydata)
    writer.Write()
    print("--- 边界条件可视化文件生成完成 ---\n")


def sample_points_in_domain_2d(points, segments, n_samples, num_outer_pts):
    """
    ### 修改后 ###
    移除了 outer_square_half_side 参数，因为它不再被需要。
    """
    print("  - 开始在2D环形域内通过高质量三角剖分生成物理点...")
    start_time = time.time()
    
    # 使用所有点来定义三角剖分的区域
    A = {'vertices': points, 'segments': segments}
    
    # 内边界点用于定义孔洞
    inner_points = points[num_outer_pts:]
    if len(inner_points) > 0:
        hole_center = np.mean(inner_points, axis=0)
        A['holes'] = [hole_center]
        print(f"    - 已识别内边界，并在 {hole_center} 设置了一个孔。")
    
    # 估算域面积 (这是一个近似值，但对于确定三角形大小足够了)
    # 使用 Shoelace 公式计算多边形面积
    def polygon_area(p):
        if len(p) < 3: return 0
        x, y = p[:, 0], p[:, 1]
        return 0.5 * np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))

    outer_area = polygon_area(points[:num_outer_pts])
    inner_area = polygon_area(inner_points)
    domain_area = outer_area - inner_area
    
    if n_samples > 0 and domain_area > 1e-9:
        max_tri_area = 2.0 * domain_area / n_samples
        opts = f'pq30a{max_tri_area:.6f}Dz'
        print(f"    - 目标点数: {n_samples}, 估算域面积: {domain_area:.2f}, 计算最大三角形面积: {max_tri_area:.6f}")
    else:
        opts = 'pq30Dz'
        print("    - 未设置目标点数或面积过小，将仅基于质量进行剖分。")
    
    print(f"    - 正在使用选项 '{opts}' 调用 triangle 库...")
    try:
        B = tr.triangulate(A, opts=opts)
    except Exception as e:
        print("\n错误: 调用 'triangle' 库失败。请确保已通过 'pip install triangle' 安装。")
        raise e
    
    domain_points = B['vertices']
    print(f"  - 三角剖分完成，生成 {len(domain_points)} 个点 (包含边界点)，耗时 {time.time() - start_time:.2f} 秒。")
    return domain_points.astype(np.float32)

# --- 辅助函数：几何计算 (新增) ---

def calculate_corner_weights(points):
    """
    根据多边形顶点的尖锐程度计算权重。
    角越尖锐（即相邻边之间的夹角越小），权重越大。

    Args:
        points (np.array): Shape (N, 2)，闭合环的顶点坐标。

    Returns:
        np.array: Shape (N,)，每个顶点的权重，已归一化，平均值为1。
    """
    num_points = len(points)
    if num_points < 3:
        return np.ones(num_points)

    cos_sims = np.zeros(num_points)
    for i in range(num_points):
        p_prev = points[(i - 1 + num_points) % num_points]
        p_curr = points[i]
        p_next = points[(i + 1) % num_points]

        # 计算指向当前点的上一条边和从当前点出发的下一条边
        vec_prev = p_curr - p_prev
        vec_next = p_next - p_curr

        # 归一化向量
        norm_prev = np.linalg.norm(vec_prev)
        norm_next = np.linalg.norm(vec_next)

        if norm_prev < 1e-9 or norm_next < 1e-9:
            # 如果边长为0，则该点无法形成角度，cos相似度设为-1 (最平滑)
            cos_sims[i] = -1.0
        else:
            vec_prev /= norm_prev
            vec_next /= norm_next
            # 计算点积，即余弦相似度
            cos_sims[i] = np.dot(vec_prev, vec_next)

    # --- 权重计算逻辑 ---
    # cos_sims 范围在 [-1, 1]
    # -1: 平滑的直线 (180度)
    #  0: 直角 (90度)
    #  1: 尖锐的回头弯 (0度)
    # 我们希望权重与尖锐程度成正比，所以权重应随 cos_sims 的增大而增大。
    # 使用 (1 + cos_sims) 将范围映射到 [0, 2]。
    # 0 表示最平滑，2 表示最尖锐。
    weights = 1.0 + cos_sims

    # 为避免权重为0，可以加一个小的基数
    weights += 0.1  # 现在的范围是 [0.1, 2.1]

    # 归一化权重，使其平均值为1，这样不会大幅改变损失的总体数量级
    if np.sum(weights) > 1e-9:
        weights = weights * (num_points / np.sum(weights))
    else:
        weights = np.ones(num_points) # 以防万一所有权重都接近0

    print(f"    - 已计算内边界角点权重，最小/最大权重: {np.min(weights):.2f}/{np.max(weights):.2f}")
    return weights



def compute_physics_loss(u_hat, points_xy):
    # ... (此函数代码与您提供的版本完全一致，此处省略)
    laplacian_loss = 0
    for i in range(u_hat.shape[1]):
       grad_u_i = torch.autograd.grad(u_hat[:, i], points_xy, torch.ones_like(u_hat[:, i]), create_graph=True)[0]
       laplacian_u_xx = torch.autograd.grad(grad_u_i[:, 0], points_xy, torch.ones_like(grad_u_i[:, 0]), create_graph=True)[0][:, 0]
       laplacian_u_yy = torch.autograd.grad(grad_u_i[:, 1], points_xy, torch.ones_like(grad_u_i[:, 1]), create_graph=True)[0][:, 1]
       laplacian_u = laplacian_u_xx + laplacian_u_yy
       target_laplacian = torch.zeros_like(laplacian_u)
       laplacian_loss = torch.mean((laplacian_u - target_laplacian) **2)
    return laplacian_loss


def solve_potential_field_with_pinn(boundary_data, pinn_config, device, num_outer_pts,name):
    """
    ### 重大修改 ###
    - 移除了 outer_square_half_side 参数。
    - 删除了硬编码计算外边界法向量的逻辑。
    - 现在直接从 boundary_data 中获取外边界的目标法向量，使其适用于任意形状的外边界。
    """
    print("\n--- 步骤 1: (PINN) 开始训练神经网络 (使用 k-最近邻投影法) ---")
    start_time = time.time()
    
    # --- 1. 准备内外边界数据 ---
    print("  - 准备训练数据...")
    all_points = boundary_data['points']
    all_segments = boundary_data['segments']
    all_vertex_normals = boundary_data['vertex_normals']
    
    inner_segments_mask = all_segments[:, 0] >= num_outer_pts
    inner_segments_indices = all_segments[inner_segments_mask]
    inner_segments_points = all_points[inner_segments_indices]
    
    inner_points_xy_np = all_points[num_outer_pts:]
    inner_target_normals_np = all_vertex_normals[num_outer_pts:]

    print("  - 计算内边界角点权重...")
    inner_loss_weights_np = calculate_corner_weights(inner_points_xy_np)
    inner_loss_weights = torch.from_numpy(inner_loss_weights_np).float().to(device)
    
    outer_points_xy_np = all_points[:num_outer_pts]
    
    # ============================ [修改点] ============================
    # 不再需要硬编码计算正方形的法向量。
    # 法向量已经在主流程中通过 get_vertex_normals_from_segments 统一计算好了。
    # 我们直接从 all_vertex_normals 中提取外边界部分即可。
    print("  - 从预计算结果中提取外边界法向量...")
    outer_target_normals_np = all_vertex_normals[:num_outer_pts]
    # =====================================================================
    
    # --- 2. 生成基础域内采样点 ---
    base_domain_pts_np = sample_points_in_domain_2d(
       points=all_points, segments=all_segments, 
       n_samples=pinn_config['num_domain_points'],
       num_outer_pts=num_outer_pts
    )
    
    # --- 3. 基于基础点，沿法线方向生成额外的点 ---
    # (此部分逻辑与您提供的版本一致，无需修改)
    print("  - 正在生成沿法线方向推进的额外采样点...")
    k = pinn_config.get('k_neighbors')
    
    _, k_normals_for_pushing = find_k_closest_projections_and_interpolate_normals(
       base_domain_pts_np, 
       inner_segments_points, 
       inner_segments_indices, 
       all_vertex_normals,
       k=k
    )
    normals_for_pushing = np.mean(k_normals_for_pushing, axis=1)
    norms_push = np.linalg.norm(normals_for_pushing, axis=1, keepdims=True)
    normals_for_pushing /= np.where(norms_push == 0, 1, norms_push)

    distances_to_push = [0.1, 0.2, 0.05]
    all_points_list = [base_domain_pts_np]

    for dist in distances_to_push:
       pushed_points = base_domain_pts_np + dist * normals_for_pushing
       all_points_list.append(pushed_points)
       print(f"    - 已生成在距离 {dist} 处的点集")

    domain_pts_xy_np = np.vstack(all_points_list)
    print(f"  - 点集增强完成: 基础点数 {len(base_domain_pts_np)}, 总域内点数 {len(domain_pts_xy_np)}")
    
    # --- 4. 为 *所有* 域内点和外边界点计算 k-最近邻投影的 d 和 u_bc ---
    # (此部分逻辑与您提供的版本一致，无需修改)
    print(f"  - 正在为全部 {len(domain_pts_xy_np)} 个域内点计算 k-最近邻 (k={k}) 距离和法向量...")
    
    mod_dists_domain, k_normals_domain = find_k_closest_projections_and_interpolate_normals(
       domain_pts_xy_np, 
       inner_segments_points, 
       inner_segments_indices, 
       all_vertex_normals,
       k=k
    )
    d_avg_domain_np = np.mean(mod_dists_domain, axis=1)
    u_bc_avg_domain_np = np.mean(k_normals_domain, axis=1)
    norms_domain = np.linalg.norm(u_bc_avg_domain_np, axis=1, keepdims=True)
    u_bc_avg_domain_np /= np.where(norms_domain == 0, 1, norms_domain)
    
    print(f"  - 正在为全部 {len(outer_points_xy_np)} 个外边界点计算 k-最近邻 (k={k}) 距离和法向量...")
    mod_dists_outer, k_normals_outer = find_k_closest_projections_and_interpolate_normals(
       outer_points_xy_np,
       inner_segments_points,
       inner_segments_indices,
       all_vertex_normals,
       k=k
    )
    d_avg_outer_np = np.mean(mod_dists_outer, axis=1)
    u_bc_avg_outer_np = np.mean(k_normals_outer, axis=1)
    norms_outer = np.linalg.norm(u_bc_avg_outer_np, axis=1, keepdims=True)
    u_bc_avg_outer_np /= np.where(norms_outer == 0, 1, norms_outer)

    # --- 5. 准备PyTorch Tensors ---
    # (此部分逻辑与您提供的版本一致，无需修改)
    p_domain_xy = torch.tensor(domain_pts_xy_np, dtype=torch.float32, requires_grad=True).to(device)
    d_avg_domain = torch.from_numpy(d_avg_domain_np).float().unsqueeze(1).to(device)
    u_bc_avg_domain = torch.from_numpy(u_bc_avg_domain_np).float().to(device)
    
    p_outer_xy = torch.tensor(outer_points_xy_np, dtype=torch.float32).to(device)
    t_outer_normals = torch.tensor(outer_target_normals_np, dtype=torch.float32).to(device)
    d_avg_outer = torch.from_numpy(d_avg_outer_np).float().unsqueeze(1).to(device)
    u_bc_avg_outer = torch.from_numpy(u_bc_avg_outer_np).float().to(device)

    p_inner_xy = torch.tensor(inner_points_xy_np, dtype=torch.float32).to(device)
    t_inner_normals = torch.tensor(inner_target_normals_np, dtype=torch.float32).to(device)
    d_avg_inner = torch.zeros(len(p_inner_xy), 1, dtype=torch.float32).to(device)
    
    # --- 6. 模型、优化器、调度器 ---
    # (此部分逻辑与您提供的版本一致，无需修改)
    pinn_model = PINN(pinn_config['network_layers']).to(device)
    optimizer = torch.optim.Adam(pinn_model.parameters(), lr=pinn_config['learning_rate'])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2000, gamma=0.5)
    
    # --- 7. 训练循环 ---
    print("  - 开始训练PINN...")
    inner_angle_weight = pinn_config.get('inner_angle_weight', 0.001)
    outer_angle_weight = pinn_config.get('outer_angle_weight', 0.001)
    print(f"    - 物理损失权重: 1.0, 内边界角度损失权重: {inner_angle_weight}, 外边界角度损失权重: {outer_angle_weight}")

    # ============================ [修改点 2] ============================
    # 为绘制收敛曲线准备
    epoch_history = []
    loss_history = []
    inner_loss_history = []
    outer_loss_history = []
    # =====================================================================

    for epoch in range(pinn_config['epochs']):
       optimizer.zero_grad()
       
       # A. 物理损失 (当前已注释)
    #    p_domain_augmented = torch.cat([p_domain_xy, d_avg_domain], dim=1)
    #    network_output_domain = pinn_model(p_domain_augmented)
    #    f_d_domain = 100*(1.0 - torch.exp(-40 * d_avg_domain))
    #    u_hat_domain = u_bc_avg_domain+f_d_domain*network_output_domain
    #    loss_physics = compute_physics_loss(u_hat_domain, p_domain_xy)
       
       # B. 内边界角度损失
       p_inner_augmented = torch.cat([p_inner_xy, d_avg_inner], dim=1)
       network_output_inner = pinn_model(p_inner_augmented)  
       # 计算每个点的原始损失 (1 - cosine_similarity)
       per_point_loss_inner = 1.0 - F.cosine_similarity(network_output_inner, t_inner_normals, dim=1)
       # 将每个点的损失乘以其对应的几何权重
       weighted_loss_inner = inner_loss_weights * per_point_loss_inner
       # 计算加权后的平均损失
       loss_inner_angle = torch.mean(weighted_loss_inner)
       
       # ============================ [修改点 1] ============================
       # C. 外边界角度损失 (已修正计算逻辑)
       p_outer_augmented = torch.cat([p_outer_xy, d_avg_outer], dim=1)
       network_output_outer = pinn_model(p_outer_augmented)
       # 计算外边界点的 f(d) 修正因子
       f_d_outer = 100 * (1.0 - torch.exp(-40 * d_avg_outer))
       # 计算外边界点的 u_hat (修正后的法向量)
       u_hat_outer = u_bc_avg_outer + f_d_outer * network_output_outer
       # 计算外边界损失
       loss_outer_angle = torch.mean(1.0 - F.cosine_similarity(u_hat_outer, t_outer_normals, dim=1))
       # =====================================================================
       
       # D. 组合损失
       total_loss =  inner_angle_weight * loss_inner_angle + outer_angle_weight * loss_outer_angle
       total_loss.backward()
       optimizer.step()
       scheduler.step()
       
       if (epoch + 1) % 100 == 0:
           print(f"Epoch [{epoch+1}/{pinn_config['epochs']}], Total Loss: {total_loss.item():.4e}, "
                 f"Inner Angle: {loss_inner_angle.item():.4e}, Outer Angle: {loss_outer_angle.item():.4e}")
           
           # ============================ [修改点 2] ============================
           # 记录损失历史
           epoch_history.append(epoch + 1)
           loss_history.append(total_loss.item())
           inner_loss_history.append(loss_inner_angle.item())
           outer_loss_history.append(loss_outer_angle.item())
           # =====================================================================
                 
    print(f"PINN训练完成，耗时: {time.time() - start_time:.2f} 秒")

    # ============================ [修改点 2] ============================
    # --- 8. 绘制并保存收敛曲线 ---
    print("  - 正在生成并保存收敛曲线图...")
    plt.figure(figsize=(12, 8))
    plt.plot(epoch_history, loss_history, label='Total Loss', linewidth=2)
    plt.plot(epoch_history, inner_loss_history, label=f'Inner Angle Loss (weighted)', linestyle='--')
    plt.plot(epoch_history, outer_loss_history, label=f'Outer Angle Loss', linestyle='--')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (log scale)')
    plt.title(name+' Training Convergence')
    plt.yscale('log')
    plt.legend()
    plt.grid(True, which="both", ls="-", alpha=0.5)
    plot_filename = 'convergence_plot.png'
    plt.savefig(plot_filename)
    plt.close()
    print(f"    - 收敛曲线图已保存至 '{plot_filename}'")
    # =====================================================================

    print("--- 2D向量场求解完成 ---\n")
    return pinn_model


# ==============================================================================
#  主执行流程 (修改后)
# ==============================================================================
if __name__ == "__main__":
    print(f"Using device: {DEVICE}")

    try:
        # 1. 读取内边界并归一化
        inner_loop_points = read_stl_and_extract_boundary(INPUT_STL_FILE+'.stl')
        normalized_inner_points, center, scale = normalize_mesh_2d(inner_loop_points)
        normalized_inner_points = ensure_winding_order(normalized_inner_points, clockwise=True)

        # ============================ [修改点 1] ============================
        # 2. 创建外边界 (使用新的偏移方法)
        # 不再使用 create_square_boundary
        outer_boundary_points = create_offset_boundary(normalized_inner_points, OUTER_BOUNDARY_OFFSET)
        num_outer_pts = len(outer_boundary_points)
        # 确保外边界的绕序与内边界相反（逆时针），这对于三角剖分定义孔洞是好习惯
        outer_boundary_points = ensure_winding_order(outer_boundary_points, clockwise=True)
        # =====================================================================

        # 3. 合并内外边界
        print("合并内外边界几何...")
        points = np.vstack([outer_boundary_points, normalized_inner_points])
        
        # 外边界线段的索引现在和内边界一样，是环形的
        outer_segments = np.array([[i, (i + 1) % num_outer_pts] for i in range(num_outer_pts)])
        
        num_inner_pts = len(normalized_inner_points)
        inner_segments_indices = np.array([[i, (i + 1) % num_inner_pts] for i in range(num_inner_pts)]) + num_outer_pts
        
        surface_segments = np.vstack([outer_segments, inner_segments_indices]).astype(np.int64)
        print(f"  - 合并完成: 总共 {len(points)} 个点, {len(surface_segments)} 个线段。")

        # 4. 计算法向量
        # 这个函数现在会同时计算出新的外边界和内边界的顶点法向量
        boundary_data = get_vertex_normals_from_segments(points, surface_segments)
        visualize_boundary_normals(points, boundary_data, BOUNDARY_CONDITIONS_VIZ_FILE)

        # ============================ [修改点 2] ============================
        # 5. 训练PINN模型
        # 不再需要传入 outer_square_half_side
        trained_pinn_model = solve_potential_field_with_pinn(
            boundary_data, PINN_CONFIG, DEVICE, 
            num_outer_pts=num_outer_pts,name=INPUT_STL_FILE
        )
        # =====================================================================

        # 6. 保存模型和必要的几何数据
        print(f"--- 正在保存训练结果 ---")
        torch.save(trained_pinn_model.state_dict(), MODEL_SAVE_PATH)
        print(f"  - 模型已保存到: '{MODEL_SAVE_PATH}'")
        
        inner_segments_mask = surface_segments[:, 0] >= num_outer_pts
        inner_segments_to_save = surface_segments[inner_segments_mask]
        
        all_vertex_normals_to_save = boundary_data['vertex_normals']

        np.savez(
            GEOMETRY_SAVE_PATH,
            normalized_inner_points=normalized_inner_points,
            outer_boundary_points=outer_boundary_points,
            outer_segments=outer_segments,
            inner_segments=inner_segments_to_save,
            all_points=points,
            all_vertex_normals=all_vertex_normals_to_save,
            center=center,
            scale=scale
        )
        print(f"  - 几何数据已保存到: '{GEOMETRY_SAVE_PATH}'")
        print(f"--- 保存完成 ---\n")
        
        print(f"\n成功! 模型训练完毕。")
        print(f"下一步: 运行 'generate_mesh.py' 来生成网格。")

    except FileNotFoundError:
        print(f"\n错误: 输入文件 '{INPUT_STL_FILE}' 未找到。")
        print("请确保该文件与脚本在同一目录下，或在 config.py 中提供完整路径。")
    except Exception as e:
        import traceback
        print(f"\n发生意外错误: {e}")
        traceback.print_exc()

