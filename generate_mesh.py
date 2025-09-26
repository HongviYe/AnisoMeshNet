import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy
import torch
import torch.nn.functional as F
import collections
import triangle as tr
import time
from scipy.spatial import KDTree
import os
import datetime

# 从本地模块导入
from config import *
from utils import *
from train_model import find_k_closest_projections_and_interpolate_normals

# 新增：定义 PLY 和 MSH 输出文件路径
BOUNDARY_LAYER_PLY_FILE = os.path.join(OUTPUT_DIR, "boundary_layer_mesh.ply")
FINAL_COMBINED_MESH_MSH_FILE = os.path.join(OUTPUT_DIR, "final_combined_mesh.msh")

# 新增：用于统计神经网络模型预测时间的全局变量
TOTAL_MODEL_INFERENCE_TIME = 0.0

# ==============================================================================
#  几何与网格质量检查辅助函数 (保持不变)
# ==============================================================================
# ... (This section remains completely unchanged) ...
def get_quad_signed_area(p0, p1, p2, p3):
    area1 = 0.5 * (p0[0]*(p1[1] - p3[1]) + p1[0]*(p3[1] - p0[1]) + p3[0]*(p0[1] - p1[1]))
    area2 = 0.5 * (p1[0]*(p2[1] - p3[1]) + p2[0]*(p3[1] - p1[1]) + p3[0]*(p1[1] - p2[1]))
    return area1 + area2

def check_quad_angles(p0, p1, p2, p3, min_deg=5.0, max_deg=175.0):
    points = [p0, p1, p2, p3]
    turn_signs = []
    for i in range(4):
        p_prev = points[(i - 1 + 4) % 4]; p_curr = points[i]; p_next = points[(i + 1) % 4]
        vec1 = p_curr - p_prev; vec2 = p_next - p_curr
        cross_product_z = vec1[0] * vec2[1] - vec1[1] * vec2[0]
        if abs(cross_product_z) < 1e-12: return False
        turn_signs.append(np.sign(cross_product_z))
    if not (np.all(s == turn_signs[0] for s in turn_signs)): return False
    min_cos = np.cos(np.deg2rad(max_deg)); max_cos = np.cos(np.deg2rad(min_deg))
    for i in range(4):
        p_prev = points[(i - 1 + 4) % 4]; p_curr = points[i]; p_next = points[(i + 1) % 4]
        vec1 = p_prev - p_curr; vec2 = p_next - p_curr
        norm1 = np.linalg.norm(vec1); norm2 = np.linalg.norm(vec2)
        if norm1 < 1e-9 or norm2 < 1e-9: return False
        cos_angle = np.dot(vec1, vec2) / (norm1 * norm2)
        if not (min_cos <= cos_angle <= max_cos): return False
    return True

def segments_intersect(p1, q1, p2, q2):
    def orientation(p, q, r):
        val = (q[1] - p[1]) * (r[0] - q[0]) - (q[0] - p[0]) * (r[1] - q[1])
        if abs(val) < 1e-9: return 0
        return 1 if val > 0 else 2
    if np.all(p1==p2) or np.all(p1==q2) or np.all(q1==p2) or np.all(q1==q2): return False
    o1 = orientation(p1, q1, p2); o2 = orientation(p1, q1, q2)
    o3 = orientation(p2, q2, p1); o4 = orientation(p2, q2, q1)
    if o1 != o2 and o3 != o4: return True
    return False


# ==============================================================================
#  网格生成与场评估函数 (已更新)
# ==============================================================================
def evaluate_pinn_field(model, points_xy_np, device, inner_geom_for_eval):
    global TOTAL_MODEL_INFERENCE_TIME
    model.eval()
    with torch.no_grad():
        k_distances, k_interpolated_normals = find_k_closest_projections_and_interpolate_normals(
            points_xy_np, inner_geom_for_eval['segments_points'], inner_geom_for_eval['segments_indices'], 
            inner_geom_for_eval['vertex_normals'], k=PINN_CONFIG.get('k_neighbors', 5))
        points_xy_tensor = torch.tensor(points_xy_np, dtype=torch.float32).to(device)
        distances_k_tensor = torch.tensor(k_distances, dtype=torch.float32).to(device)
        normals_k_tensor = torch.tensor(k_interpolated_normals, dtype=torch.float32).to(device)
        temperature = PINN_CONFIG.get('weighting_temperature', 0.01)
        weights = F.softmax(-distances_k_tensor / temperature, dim=1)
        d_avg = torch.sum(weights * distances_k_tensor, dim=1, keepdim=True)
        u_bc_avg = torch.sum(weights.unsqueeze(-1) * normals_k_tensor, dim=1)
        augmented_input = torch.cat([points_xy_tensor, d_avg], dim=1)
        
        # --- 计时开始 ---
        start_time = time.time()
        network_output = model(augmented_input)
        # --- 计时结束 ---
        end_time = time.time()
        TOTAL_MODEL_INFERENCE_TIME += (end_time - start_time)

        f_d = 30*(1.0 - torch.exp(-25*d_avg))
        u_hat = u_bc_avg + f_d * network_output
        return u_hat.cpu().numpy()

def evaluate_pinn_field_components(model, points_xy_np, device, inner_geom_for_eval):
    global TOTAL_MODEL_INFERENCE_TIME
    model.eval()
    with torch.no_grad():
        k_distances, k_interpolated_normals = find_k_closest_projections_and_interpolate_normals(
            points_xy_np, inner_geom_for_eval['segments_points'], inner_geom_for_eval['segments_indices'], 
            inner_geom_for_eval['vertex_normals'], k=PINN_CONFIG.get('k_neighbors', 5))
        points_xy_tensor = torch.tensor(points_xy_np, dtype=torch.float32).to(device)
        distances_k_tensor = torch.tensor(k_distances, dtype=torch.float32).to(device)
        normals_k_tensor = torch.tensor(k_interpolated_normals, dtype=torch.float32).to(device)
        temperature = PINN_CONFIG.get('weighting_temperature', 0.01)
        weights = F.softmax(-distances_k_tensor / temperature, dim=1)
        d_avg = torch.sum(weights * distances_k_tensor, dim=1, keepdim=True)
        u_bc_avg = torch.sum(weights.unsqueeze(-1) * normals_k_tensor, dim=1)
        augmented_input = torch.cat([points_xy_tensor, d_avg], dim=1)
        
        # --- 计时开始 ---
        start_time = time.time()
        network_output = model(augmented_input)
        # --- 计时结束 ---
        end_time = time.time()
        TOTAL_MODEL_INFERENCE_TIME += (end_time - start_time)

        f_d = 100*(1.0 - torch.exp(-40*d_avg))
        u_hat = u_bc_avg + f_d * network_output
        return u_hat.cpu().numpy(), u_bc_avg.cpu().numpy(), network_output.cpu().numpy()

def create_visualization_annulus_mesh(outer_boundary_points, outer_boundary_segments, inner_boundary_points, inner_boundary_segments):
    num_outer_pts = len(outer_boundary_points)
    all_points = np.vstack([outer_boundary_points, inner_boundary_points])
    inner_segments_offset = inner_boundary_segments + num_outer_pts
    all_segments = np.vstack([outer_boundary_segments, inner_segments_offset])
    hole_point = np.mean(inner_boundary_points, axis=0)
    A = {'vertices': all_points, 'segments': all_segments, 'holes': [hole_point]}
    opts = 'pq5a0.005Y'
    try:
        B = tr.triangulate(A, opts=opts)
        return B['vertices'], B['triangles']
    except Exception as e:
        print(f"  - 错误: 为可视化创建背景网格失败: {e}")
        return np.array([]), np.array([])

def visualize_field_on_unstructured_mesh(mesh_points, mesh_triangles, vector_field_2d, field_name, output_filename):
    print(f"\n--- 正在可视化场 '{field_name}' 并保存到 {output_filename} ---")
    polydata = vtk.vtkPolyData()
    points_3d = np.hstack([mesh_points, np.zeros((len(mesh_points), 1))])
    vtk_points = vtk.vtkPoints()
    vtk_points.SetData(numpy_to_vtk(points_3d, deep=True))
    polydata.SetPoints(vtk_points)
    polys = vtk.vtkCellArray()
    for tri_indices in mesh_triangles:
        triangle = vtk.vtkTriangle()
        triangle.GetPointIds().SetId(0, tri_indices[0])
        triangle.GetPointIds().SetId(1, tri_indices[1])
        triangle.GetPointIds().SetId(2, tri_indices[2])
        polys.InsertNextCell(triangle)
    polydata.SetPolys(polys)
    vectors_3d = np.hstack([vector_field_2d, np.zeros((len(vector_field_2d), 1))])
    vtk_vectors = numpy_to_vtk(vectors_3d, deep=True)
    vtk_vectors.SetName(field_name)
    polydata.GetPointData().SetVectors(vtk_vectors)
    writer = vtk.vtkPolyDataWriter()
    writer.SetFileName(output_filename)
    writer.SetInputData(polydata)
    writer.Write()
    print(f"  - 可视化文件保存成功。")

# ==============================================================================
#  (所有其他函数保持不变)
# ...
# ==============================================================================

def generate_advancing_front_mesh(model, base_points, surface_segments, 
                                  num_layers, first_layer_thickness, growth_rate, 
                                  device, inner_geom_for_eval):
    """
    使用推进前沿法生成边界层网格。
    V2.1版本修改:
    1.  动态步长调整: 根据前沿的局部几何形状（凹凸性）和PINN场方向，
        为每个推进点计算一个独特的、经过修正的步长。这有助于在凹角处
        推进更多，在凸角处推进更少，从而使前沿更平滑，提高单元质量。
    2.  隐式层数控制: 通过动态步长调整，从根本上减少了导致局部推进
        停止的坏单元的产生，从而自然地缓解了相邻单元层数差异过大的问题，
        这比添加硬性的层数约束更为鲁棒。
    3.  问题点识别与处理 (新增): 识别出前沿上几何不明确的点 (如邻居数不为2)，
        并阻止在这些点上生成新的单元，从而在复杂区域优雅地停止推进。
    """
    print(f"--- Step 2: Generating {num_layers}-layer boundary layer mesh using advancing front method (V2.1 logic) ---")
    all_points = list(base_points)
    generated_quads = []
    
    # 确保初始前沿的法线朝外 (逆时针)
    initial_front = []
    # 检查初始边界的绕序
    if get_quad_signed_area(base_points[0], base_points[1], base_points[2], base_points[3]) < 0:
        print("  - Initial boundary is clockwise, reversing front to ensure normals point outwards (CCW).")
        initial_front = [tuple(seg[::-1]) for seg in surface_segments]
    else:
        print("  - Initial boundary is counter-clockwise (CCW).")
        initial_front = [tuple(seg) for seg in surface_segments]

    outer_boundary_edges = set(initial_front)
    current_thickness = first_layer_thickness

    for layer_idx in range(num_layers):
        if not outer_boundary_edges:
            print(f"  - Front has vanished before generating layer {layer_idx + 1}. Terminating early.")
            break
        print(f"  - Advancing to generate layer {layer_idx + 1}... (Outer boundary edges: {len(outer_boundary_edges)}, Base thickness: {current_thickness:.4f})")

        # ==================================================================
        #  修改1: 动态步长计算
        # ==================================================================
        
        # STAGE 1A: 分析当前前沿的几何形状
        front_point_neighbors = collections.defaultdict(list)
        for p1_idx, p2_idx in outer_boundary_edges:
            front_point_neighbors[p1_idx].append(p2_idx)
            front_point_neighbors[p2_idx].append(p1_idx)

        boundary_point_indices = sorted(list(front_point_neighbors.keys()))
        boundary_points_coords = np.array([all_points[i] for i in boundary_point_indices])
        
        # STAGE 1B: 在所有前沿点上评估PINN场，得到基础推进方向
        direction_vecs = evaluate_pinn_field(model, boundary_points_coords, device, inner_geom_for_eval)
        norms = np.linalg.norm(direction_vecs, axis=1, keepdims=True)
        norms[norms < 1e-9] = 1.0
        normalized_vecs = direction_vecs / norms

        # STAGE 1C: 为每个点计算局部修正后的步长
        local_thicknesses = []
        # 创建从点索引到其在 boundary_points_coords 数组中位置的映射
        point_idx_to_array_pos = {p_idx: i for i, p_idx in enumerate(boundary_point_indices)}
        
        # ==================================================================
        #  新增: 引入 problematic_points **来记录不应推进的点
        # ==================================================================
        problematic_points = set()

        for p_curr_idx in boundary_point_indices:
            neighbors = front_point_neighbors[p_curr_idx]
            # 对于闭合环，每个点应该有两个邻居
            if len(neighbors) != 2:
                # 如果不是 (例如，开放边界的端点)，则标记为问题点
                # print(f"  - Note: Point {p_curr_idx} has {len(neighbors)} neighbors (not 2), flagging as problematic.")
                problematic_points.add(p_curr_idx)
                local_thicknesses.append(current_thickness) # 仍然需要一个占位符厚度
                continue

            # 确定 p_prev 和 p_next 以保持一致的绕序 (CCW)
            # 我们需要找到哪个邻居构成了 (neighbor, p_curr_idx) 这条边
            p_next_idx = -1
            for neighbor_idx in neighbors:
                if (neighbor_idx, p_curr_idx) in outer_boundary_edges:
                    p_prev_idx = neighbor_idx
                    # 另一个邻居就是 p_next
                    p_next_idx = next(n for n in neighbors if n != p_prev_idx)
                    break
            
            # 如果没找到，说明顺序有问题，标记为问题点
            if p_next_idx == -1:
                # print(f"  - Note: Could not determine CCW order for point {p_curr_idx}, flagging as problematic.")
                problematic_points.add(p_curr_idx)
                local_thicknesses.append(current_thickness) # 占位符厚度
                continue

            p_prev_coord = np.array(all_points[p_prev_idx])
            p_curr_coord = np.array(all_points[p_curr_idx])
            p_next_coord = np.array(all_points[p_next_idx])

            # 计算凹凸性 (Concavity)
            vec_in = p_curr_coord - p_prev_coord
            vec_out = p_next_coord - p_curr_coord
            cross_product_z = vec_in[0] * vec_out[1] - vec_in[1] * vec_out[0]
            # 对于CCW前沿: z > 0 -> 左转 -> 凸角; z < 0 -> 右转 -> 凹角
            # 我们希望凹角(+)推进更多，凸角(-)推进更少
            concavity = -np.sign(cross_product_z) if abs(cross_product_z) > 1e-9 else 0.0

            # 计算几何法线 (Geometric Normal)
            normal_in = np.array([-vec_in[1], vec_in[0]])
            normal_out = np.array([-vec_out[1], vec_out[0]])
            norm_in = np.linalg.norm(normal_in)
            norm_out = np.linalg.norm(normal_out)
            if norm_in > 1e-9: normal_in /= norm_in
            if norm_out > 1e-9: normal_out /= norm_out
            
            # 计算PINN方向与几何法线的夹角余弦
            array_pos = point_idx_to_array_pos[p_curr_idx]
            pinn_dir = normalized_vecs[array_pos]
            cos_angle = min(abs(np.dot(pinn_dir, normal_in)), abs(np.dot(pinn_dir, normal_out)))
            cos_angle = np.clip(cos_angle, 0, 1.0) # 避免浮点误差

            # 应用修正公式
            if cos_angle < 0.9:
                thickness_modifier = (1.0 + 0.5 * (1.0 - cos_angle) * concavity)
            else:
                thickness_modifier = 1.0

            # 计算修正后的厚度
            local_thickness = current_thickness * thickness_modifier
            local_thicknesses.append(local_thickness)

        # STAGE 1D: 使用局部修正后的步长计算新点的位置
        local_thicknesses_np = np.array(local_thicknesses).reshape(-1, 1)
        new_points_coords = boundary_points_coords + normalized_vecs * local_thicknesses_np

        # ==================================================================
        #  (原始代码的其余部分保持不变)
        # ==================================================================

        # STAGE 2: 创建新点并构建和验证四边形
        old_idx_to_new_idx_map = {}
        new_points_to_add = []
        for old_idx, new_coord in zip(boundary_point_indices, new_points_coords):
            new_idx = len(all_points) + len(new_points_to_add)
            old_idx_to_new_idx_map[old_idx] = new_idx
            new_points_to_add.append(new_coord)
        
        all_points.extend(new_points_to_add)

        candidate_quads = []
        for p0_idx, p1_idx in list(outer_boundary_edges):
            # ==================================================================
            #  新增: 如果边的任一端点是问题点，则跳过，不为此边生成四边形
            # ==================================================================
            if p0_idx in problematic_points or p1_idx in problematic_points:
                continue

            p0, p1 = all_points[p0_idx], all_points[p1_idx]
            if p0_idx not in old_idx_to_new_idx_map or p1_idx not in old_idx_to_new_idx_map:
                continue
            p3_idx = old_idx_to_new_idx_map[p0_idx]
            p2_idx = old_idx_to_new_idx_map[p1_idx]
            p3, p2 = all_points[p3_idx], all_points[p2_idx]
            if check_quad_angles(p0, p1, p2, p3, min_deg=4.0, max_deg=176.0):
                candidate_quads.append({
                    'indices': (p0_idx, p1_idx, p2_idx, p3_idx),
                    'coords': (p0, p1, p2, p3),
                    'new_edges': [(p0, p3), (p1, p2), (p2, p3)]
                })

        if not candidate_quads:
            print("  - Warning: No valid candidate quads were generated. Terminating generation.")
            all_points = all_points[:-len(new_points_to_add)]
            break

        # STAGE 3: 碰撞检测与最终选择 (逻辑不变)
        static_boundary_coords = np.array([[all_points[s[0]], all_points[s[1]]] for s in outer_boundary_edges])
        all_candidate_edges = []
        for i, cand in enumerate(candidate_quads):
            p0, p1, p2, p3 = cand['coords']
            all_candidate_edges.extend([
                {'source_idx': i, 'edge': (p0, p1)}, {'source_idx': i, 'edge': (p1, p2)},
                {'source_idx': i, 'edge': (p2, p3)}, {'source_idx': i, 'edge': (p3, p0)}
            ])

        valid_candidates = []
        for i, cand_A in enumerate(candidate_quads):
            is_valid = True
            for edge_a in cand_A['new_edges']:
                for seg_b in static_boundary_coords:
                    if segments_intersect(edge_a[0], edge_a[1], seg_b[0], seg_b[1]):
                        is_valid = False; break
                if not is_valid: break
                for edge_info_b in all_candidate_edges:
                    if edge_info_b['source_idx'] == i: continue
                    if segments_intersect(edge_a[0], edge_a[1], edge_info_b['edge'][0], edge_info_b['edge'][1]):
                        is_valid = False; break
                if not is_valid: break
            if is_valid:
                valid_candidates.append(cand_A)

        if not valid_candidates:
            print("  - Warning: All candidate quads failed collision detection. Terminating generation.")
            all_points = all_points[:-len(new_points_to_add)]
            break

        # STAGE 4: 更新前沿 (逻辑不变)
        next_outer_boundary_edges = outer_boundary_edges.copy()
        for quad_info in valid_candidates:
            p0_idx, p1_idx, p2_idx, p3_idx = quad_info['indices']
            if (p0_idx, p1_idx) not in next_outer_boundary_edges:
                continue
            generated_quads.append((p0_idx, p1_idx, p2_idx, p3_idx))
            next_outer_boundary_edges.remove((p0_idx, p1_idx))
            next_outer_boundary_edges.add((p3_idx, p2_idx))

        outer_boundary_edges = next_outer_boundary_edges
        current_thickness *= growth_rate

    print(f"--- Boundary layer mesh generation complete, with {len(generated_quads)} valid quads. ---")
    all_points_np = np.array(all_points)
    final_front = list(outer_boundary_edges)
    return all_points_np, generated_quads, final_front


def retreat_n_layers(all_points_list, all_quads_list, final_front_edges, 
                     num_layers_to_retreat, num_base_points):
    print(f"\n--- 步骤 2.5: 从边界层网格中退后 {num_layers_to_retreat} 层 ---")
    
    current_quads = list(all_quads_list)
    current_front = list(final_front_edges)
    for i in range(num_layers_to_retreat):
        if not current_front or not current_quads:
            print(f"  - 警告: 在退后第 {i + 1} 层之前，网格已无更多层可退。提前终止。")
            break
        print(f"  - 正在退后第 {i + 1}/{num_layers_to_retreat} 层...")
        front_set = set(current_front)
        quads_to_keep_this_iter = []
        new_outer_front_edges_this_iter = []
        for p0, p1, p2, p3 in current_quads:
            if (p3, p2) in front_set:
                new_outer_front_edges_this_iter.append((p0, p1))
            else:
                quads_to_keep_this_iter.append((p0, p1, p2, p3))
        num_removed = len(current_quads) - len(quads_to_keep_this_iter)
        if num_removed == 0:
            print("  - 警告: 在此迭代中未能移除任何单元，可能是前沿定义不匹配。终止退后。")
            break
        print(f"    - 移除了 {num_removed} 个单元。")
        current_quads = quads_to_keep_this_iter
        current_front = new_outer_front_edges_this_iter
    print(f"--- 退后完成。最终边界层网格包含 {len(current_quads)} 个单元。 ---")
    
    print("  - 正在从剩余的四边形中提取完整的拓扑边界...")
    if not current_quads:
        print("  - 没有剩余的四边形，无法提取边界。")
        return vtk.vtkUnstructuredGrid(), np.array([]), np.array([]), []

    edge_counts = collections.defaultdict(int)
    for p0, p1, p2, p3 in current_quads:
        edges = [(p0, p1), (p1, p2), (p2, p3), (p3, p0)]
        for u, v in edges:
            edge_key = tuple(sorted((u, v)))
            edge_counts[edge_key] += 1

    all_boundary_edges = [edge for edge, count in edge_counts.items() if count == 1]
    
    inner_boundary_edges = []
    outer_boundary_edges = []
    for u, v in all_boundary_edges:
        if u < num_base_points and v < num_base_points:
            inner_boundary_edges.append((u, v))
        else:
            outer_boundary_edges.append((u, v))

    print(f"  - 识别出 {len(all_boundary_edges)} 条总边界边: {len(inner_boundary_edges)} (内) + {len(outer_boundary_edges)} (外)。")
    print(f"  - 仅使用 {len(outer_boundary_edges)} 条外边界边进行过渡网格生成。")

    true_boundary_edges = outer_boundary_edges

    retreated_grid = vtk.vtkUnstructuredGrid()
    all_points_np_3d = np.hstack([all_points_list, np.zeros((len(all_points_list), 1))])
    vtk_all_points = vtk.vtkPoints()
    vtk_all_points.SetData(numpy_to_vtk(all_points_np_3d, deep=True))
    retreated_grid.SetPoints(vtk_all_points)
    for quad_indices in current_quads:
        quad = vtk.vtkQuad()
        p_ids = quad.GetPointIds()
        p_ids.SetId(0, quad_indices[0]); p_ids.SetId(1, quad_indices[1])
        p_ids.SetId(2, quad_indices[2]); p_ids.SetId(3, quad_indices[3])
        retreated_grid.InsertNextCell(quad.GetCellType(), p_ids)
    if current_quads:
        quad_ids = vtk.vtkIntArray()
        quad_ids.SetName("DomainID")
        quad_ids.SetNumberOfComponents(1)
        for _ in range(len(current_quads)):
            quad_ids.InsertNextValue(1)
        retreated_grid.GetCellData().AddArray(quad_ids)

    if not true_boundary_edges:
        return retreated_grid, np.array([]), np.array([]), current_quads

    new_outer_indices = sorted(list(set(idx for seg in true_boundary_edges for idx in seg)))
    new_outer_points = all_points_list[new_outer_indices]
    
    outer_idx_map = {old_idx: new_idx for new_idx, old_idx in enumerate(new_outer_indices)}
    new_outer_segments = np.array([[outer_idx_map[s[0]], outer_idx_map[s[1]]] for s in true_boundary_edges])

    return retreated_grid, new_outer_points, new_outer_segments, current_quads

# ==============================================================================
#  网格保存函数 (已更新)
# ==============================================================================

def save_boundary_layer_as_ply(points, quads, output_filename):
    """
    Saves the boundary layer mesh in PLY format.
    """
    print(f"\n--- 正在将边界层网格保存为 .ply 文件到 {output_filename} ---")
    num_points = len(points)
    num_quads = len(quads)
    try:
        with open(output_filename, 'w') as f:
            # Header
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {num_points}\n")
            f.write("property float x\n")
            f.write("property float y\n")
            f.write("property float z\n")
            f.write(f"element face {num_quads}\n")
            f.write("property list uchar int vertex_indices\n")
            f.write("end_header\n")

            # Vertices
            for i in range(num_points):
                f.write(f"{points[i, 0]:.8f} {points[i, 1]:.8f} {0.0:.8f}\n")

            # Faces (Quads)
            for quad in quads:
                p0, p1, p2, p3 = quad
                f.write(f"4 {p0} {p1} {p2} {p3}\n")
        
        print(f"  - 成功保存 {num_points} 个顶点和 {num_quads} 个四边形面。")
    except Exception as e:
        print(f"  - 错误: 保存 .ply 文件失败: {e}")

# ==============================================================================
#  过渡网格与合并函数
# ==============================================================================
def create_transition_triangle_mesh(outer_boundary_points, outer_boundary_segments, inner_boundary_points, inner_boundary_segments):
    print("\n--- 步骤 3: 生成过渡区域的三角网格 ---")
    if len(inner_boundary_points) < 3 or len(inner_boundary_segments) < 3:
        print("  - 警告：过渡网格的内边界点或边过少，无法生成三角网格。")
        return np.array([]), np.array([])
    inner_boundary_points = ensure_winding_order(inner_boundary_points, clockwise=False)
    outer_boundary_points = ensure_winding_order(outer_boundary_points, clockwise=False)

    num_outer_pts = len(outer_boundary_points)
    all_points = np.vstack([outer_boundary_points, inner_boundary_points])
    inner_segments_offset = inner_boundary_segments + num_outer_pts
    all_segments = np.vstack([outer_boundary_segments, inner_segments_offset])
    mean_inner = np.mean(inner_boundary_points, axis=0)
    if not (np.all(mean_inner > np.min(outer_boundary_points, axis=0)) and np.all(mean_inner < np.max(outer_boundary_points, axis=0))):
        print("  - 警告：内边界可能不在外边界内部，三角剖分可能会失败。")
    
    A = {'vertices': all_points, 'segments': all_segments, 'holes': [np.mean(inner_boundary_points, axis=0)]}
    opts = 'pqVYY30a5B' 
    print(f"  - 正在使用选项 '{opts}' 调用 triangle 库...")
    try:
        B = tr.triangulate(A, opts=opts)
        tri_points = B['vertices'].astype(np.float32); tri_connectivity = B['triangles'].astype(np.int64)
        print(f"--- 三角网格生成完成，共 {len(tri_connectivity)} 个三角形。 ---")
    except Exception as e:
        print(f"  - 错误: Triangle 库执行失败: {e}")
        return np.array([]), np.array([])
    return tri_points, tri_connectivity

def save_triangle_input_as_vtk(outer_boundary_points, outer_boundary_segments, 
                               inner_boundary_points, inner_boundary_segments, 
                               output_filename):
    print(f"\n--- 正在将 Triangle 输入的线网格保存到 {output_filename} ---")
    if len(inner_boundary_points) == 0 or len(outer_boundary_points) == 0:
        print("  - 警告: 边界点为空，无法保存调试文件。")
        return
    num_outer_pts = len(outer_boundary_points)
    all_points = np.vstack([outer_boundary_points, inner_boundary_points])
    inner_segments_offset = inner_boundary_segments + num_outer_pts
    all_segments = np.vstack([outer_boundary_segments, inner_segments_offset])
    polydata = vtk.vtkPolyData()
    points_3d = np.hstack([all_points, np.zeros((len(all_points), 1))])
    vtk_points = vtk.vtkPoints(); vtk_points.SetData(numpy_to_vtk(points_3d, deep=True))
    polydata.SetPoints(vtk_points)
    vtk_lines = vtk.vtkCellArray()
    for seg in all_segments:
        line = vtk.vtkLine(); line.GetPointIds().SetId(0, seg[0]); line.GetPointIds().SetId(1, seg[1])
        vtk_lines.InsertNextCell(line)
    polydata.SetLines(vtk_lines)
    boundary_ids = vtk.vtkIntArray(); boundary_ids.SetName("BoundaryID"); boundary_ids.SetNumberOfComponents(1)
    num_outer_segs = len(outer_boundary_segments)
    for i in range(len(all_segments)):
        boundary_ids.InsertNextValue(1 if i < num_outer_segs else 2)
    polydata.GetCellData().AddArray(boundary_ids)
    writer = vtk.vtkPolyDataWriter(); writer.SetFileName(output_filename); writer.SetInputData(polydata)
    writer.Write()
    print(f"  - 保存成功。现在可以在 ParaView 等软件中打开此文件进行检查。")

def merge_and_save_meshes(quad_grid, tri_points, tri_connectivity, output_filename):
    print("\n--- 步骤 4: 合并边界层网格和过渡网格 ---")
    append_filter = vtk.vtkAppendFilter()
    append_filter.AddInputData(quad_grid)
    if tri_points.size > 0 and tri_connectivity.size > 0:
        tri_grid = vtk.vtkUnstructuredGrid()
        points_3d = np.hstack([tri_points, np.zeros((len(tri_points), 1))])
        vtk_points = vtk.vtkPoints(); vtk_points.SetData(numpy_to_vtk(points_3d, deep=True))
        tri_grid.SetPoints(vtk_points)
        for tri_verts in tri_connectivity:
            tri = vtk.vtkTriangle()
            tri.GetPointIds().SetId(0, tri_verts[0]); tri.GetPointIds().SetId(1, tri_verts[1]); tri.GetPointIds().SetId(2, tri_verts[2])
            tri_grid.InsertNextCell(tri.GetCellType(), tri.GetPointIds())
        tri_ids = vtk.vtkIntArray(); tri_ids.SetName("DomainID"); tri_ids.SetNumberOfComponents(1)
        for _ in range(len(tri_connectivity)):
            tri_ids.InsertNextValue(2)
        tri_grid.GetCellData().AddArray(tri_ids)
        append_filter.AddInputData(tri_grid)
    else:
        print("  - 未提供有效的三角网格，仅保存边界层网格。")
    append_filter.Update()
    merged_grid = append_filter.GetOutput()
    writer = vtk.vtkUnstructuredGridWriter()
    writer.SetFileName(output_filename); writer.SetInputData(merged_grid)
    writer.Write()
    print(f"--- 网格合并完成并已保存为 VTK 到 {output_filename} ---")
    return merged_grid

def save_combined_mesh_as_msh(merged_grid, output_filename):
    """
    Saves the final combined (quad+tri) mesh in Gmsh MSH version 2.2 format.
    """
    print(f"\n--- 步骤 5: 将合并后的网格保存为 MSH 文件到 {output_filename} ---")
    
    if not merged_grid or merged_grid.GetNumberOfPoints() == 0 or merged_grid.GetNumberOfCells() == 0:
        print("  - 错误: 提供的网格为空，无法保存 MSH 文件。")
        return

    try:
        points_np = vtk_to_numpy(merged_grid.GetPoints().GetData())
        num_points = merged_grid.GetNumberOfPoints()
        num_cells = merged_grid.GetNumberOfCells()
        domain_ids = vtk_to_numpy(merged_grid.GetCellData().GetArray("DomainID"))

        with open(output_filename, 'w') as f:
            # Header
            f.write("$MeshFormat\n")
            f.write("2.2 0 8\n")
            f.write("$EndMeshFormat\n")

            # Nodes
            f.write("$Nodes\n")
            f.write(f"{num_points}\n")
            for i in range(num_points):
                # MSH nodes are 1-based
                f.write(f"{i + 1} {points_np[i, 0]:.15e} {points_np[i, 1]:.15e} {points_np[i, 2]:.15e}\n")
            f.write("$EndNodes\n")

            # Elements
            f.write("$Elements\n")
            f.write(f"{num_cells}\n")
            for i in range(num_cells):
                cell = merged_grid.GetCell(i)
                point_ids = cell.GetPointIds()
                
                # MSH elements are 1-based
                elm_number = i + 1
                
                # Tags: 1st is physical entity (our DomainID), 2nd is geometrical entity (can be 1)
                num_tags = 2
                physical_tag = domain_ids[i]
                geometrical_tag = 1

                # Element type
                if cell.GetCellType() == vtk.VTK_TRIANGLE:
                    elm_type = 2 # 3-node triangle
                    node_ids = [point_ids.GetId(j) + 1 for j in range(3)] # 1-based indices
                    f.write(f"{elm_number} {elm_type} {num_tags} {physical_tag} {geometrical_tag} {' '.join(map(str, node_ids))}\n")
                elif cell.GetCellType() == vtk.VTK_QUAD:
                    elm_type = 3 # 4-node quad
                    node_ids = [point_ids.GetId(j) + 1 for j in range(4)] # 1-based indices
                    f.write(f"{elm_number} {elm_type} {num_tags} {physical_tag} {geometrical_tag} {' '.join(map(str, node_ids))}\n")
            f.write("$EndElements\n")
        
        print(f"--- MSH 文件保存成功, 包含 {num_points} 个节点和 {num_cells} 个单元。 ---")
    except Exception as e:
        print(f"  - 错误: 保存 MSH 文件失败: {e}")

# ==============================================================================
#  主执行流程
# ==============================================================================
if __name__ == "__main__":
    print(f"Using device: {DEVICE}")
    try:
        # --- 步骤 0: 创建包围盒 ---
        print("--- 步骤 0: 创建一个 10x10 的方形包围盒作为外边界 ---")
        box_half_size = 5.0
        box_points = np.array([
            [-box_half_size, -box_half_size], [ box_half_size, -box_half_size],
            [ box_half_size,  box_half_size], [-box_half_size,  box_half_size]
        ], dtype=np.float32)
        box_segments = np.array([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=np.int64)
        print(f"  - 包围盒创建成功\n")

        # --- 步骤 1: 加载模型和内边界 ---
        print(f"--- 步骤 1: 正在加载预训练模型和内边界几何数据 ---")
        data = np.load(GEOMETRY_SAVE_PATH, allow_pickle=True)
        normalized_inner_points = data['normalized_inner_points']
        inner_segments = data['inner_segments']
        all_points = data['all_points']
        all_vertex_normals = data['all_vertex_normals']
        print(f"  - 从 '{GEOMETRY_SAVE_PATH}' 加载内边界几何数据成功。")
        
        inner_geom_for_eval = {
            'segments_points': all_points[inner_segments],
            'segments_indices': inner_segments,
            'vertex_normals': all_vertex_normals
        }
        model = PINN(PINN_CONFIG['network_layers']).to(DEVICE)
        model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=DEVICE))
        model.eval()
        print(f"  - 从 '{MODEL_SAVE_PATH}' 加载模型权重成功。")
        print(f"--- 加载完成 ---")

        # --- 步骤 1.6: 可视化 ---
        print("\n--- 步骤 1.6: 在环形区域上生成场的可视化文件 ---")
        num_inner_pts_vis = len(normalized_inner_points)
        inner_segments_vis = np.array([[i, (i + 1) % num_inner_pts_vis] for i in range(num_inner_pts_vis)])
        print("  - 正在为可视化创建背景三角网格...")
        vis_mesh_points, vis_mesh_triangles = create_visualization_annulus_mesh(
            box_points, box_segments, normalized_inner_points, inner_segments_vis
        )
        if vis_mesh_points.size == 0:
            print("  - 警告: 未能生成可视化背景网格，跳过场可视化步骤。")
        else:
            print(f"  - 可视化网格创建成功，包含 {len(vis_mesh_points)} 个点和 {len(vis_mesh_triangles)} 个三角形。")
            print("  - 正在可视化网格点上评估PINN场...")
            final_field, interpolated_field, network_field = evaluate_pinn_field_components(
                model, vis_mesh_points.astype(np.float32), DEVICE, inner_geom_for_eval
            )
            print("  - 场评估完成。")
            visualize_field_on_unstructured_mesh(vis_mesh_points, vis_mesh_triangles, final_field, "Final_Field_u_hat", FINAL_VECTOR_FIELD_VTK)
            visualize_field_on_unstructured_mesh(vis_mesh_points, vis_mesh_triangles, interpolated_field, "Interpolated_Normals_u_bc", INTERPOLATED_NORMAL_FIELD_VTK)
            visualize_field_on_unstructured_mesh(vis_mesh_points, vis_mesh_triangles, network_field, "Network_Output", NETWORK_OUTPUT_FIELD_VTK)
        
        print("--- 场可视化完成 ---\n")

        # --- 步骤 2: 生成边界层网格 ---
        num_inner_pts = len(normalized_inner_points)
        inner_segments_for_meshing = np.array([[i, (i + 1) % num_inner_pts] for i in range(num_inner_pts)])
        all_points_np, generated_quads, final_front = generate_advancing_front_mesh(
            model=model, base_points=normalized_inner_points, surface_segments=inner_segments_for_meshing,
            num_layers=MESH_GENERATION_CONFIG['num_layers'], 
            first_layer_thickness=MESH_GENERATION_CONFIG['first_layer_thickness'],
            growth_rate=MESH_GENERATION_CONFIG['growth_rate'], device=DEVICE,
            inner_geom_for_eval=inner_geom_for_eval)

        # --- 步骤 2.5: 退后n层 ---
        num_to_retreat = MESH_GENERATION_CONFIG.get('num_layers_to_retreat', 1)
        quad_layer_grid, outer_layer_points, outer_layer_segments, final_quads = retreat_n_layers(
            all_points_list=all_points_np,
            all_quads_list=generated_quads,
            final_front_edges=final_front,
            num_layers_to_retreat=num_to_retreat,
            num_base_points=len(normalized_inner_points) 
        )

        # --- 步骤 2.6: 保存边界层为 PLY 格式 ---
        save_boundary_layer_as_ply(points=all_points_np, quads=final_quads, output_filename=BOUNDARY_LAYER_PLY_FILE)

        # --- 步骤 3: 生成过渡网格 ---
        save_triangle_input_as_vtk(
            outer_boundary_points=box_points, outer_boundary_segments=box_segments,
            inner_boundary_points=outer_layer_points, inner_boundary_segments=outer_layer_segments,
            output_filename=TRIANGLE_INPUT_DEBUG_FILE)
        tri_points, tri_connectivity = create_transition_triangle_mesh(
            outer_boundary_points=box_points, outer_boundary_segments=box_segments,
            inner_boundary_points=outer_layer_points, inner_boundary_segments=outer_layer_segments)

        # --- 步骤 4: 合并网格并保存为 VTK ---
        merged_grid = merge_and_save_meshes(
            quad_grid=quad_layer_grid, tri_points=tri_points,
            tri_connectivity=tri_connectivity, output_filename=FINAL_COMBINED_MESH_FILE)
        
        # --- 步骤 5: 将合并后的网格保存为 MSH ---
        save_combined_mesh_as_msh(merged_grid, FINAL_COMBINED_MESH_MSH_FILE)
        
        print(f"\n成功! 所有流程执行完毕。")
        print(f"  --- 统计信息 ---")
        print(f"  - 神经网络模型预测总耗时: {TOTAL_MODEL_INFERENCE_TIME:.4f} 秒")
        print(f"  --- 可视化文件 ---")
        print(f"  - 最终场 (u_hat): '{FINAL_VECTOR_FIELD_VTK}'")
        print(f"  - k-NN插值场 (u_bc_avg): '{INTERPOLATED_NORMAL_FIELD_VTK}'")
        print(f"  - 神经网络输出场: '{NETWORK_OUTPUT_FIELD_VTK}'")
        print(f"  --- 网格文件 ---")
        print(f"  - 边界层网格 (.ply): '{BOUNDARY_LAYER_PLY_FILE}'")
        print(f"  - 最终混合网格 (.vtk): '{FINAL_COMBINED_MESH_FILE}'")
        print(f"  - 最终混合网格 (.msh): '{FINAL_COMBINED_MESH_MSH_FILE}'")
        print(f"  --- 调试文件 ---")
        print(f"  - (调试) Triangle输入线网格: '{TRIANGLE_INPUT_DEBUG_FILE}'")

    except FileNotFoundError as e:
        print(f"\n错误: 找不到文件: {e}")
        print("请确保模型文件和几何文件存在，并先成功运行 'train_model.py'。")
    except Exception as e:
        import traceback
        print(f"\n发生意外错误: {e}")
        traceback.print_exc()

