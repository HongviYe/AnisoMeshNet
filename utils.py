# utils.py

import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy, numpy_to_vtk
import collections
import torch
import torch.nn as nn

# ==============================================================================
#  PINN 模型定义
# ==============================================================================
class PINN(nn.Module):
    """定义物理信息神经网络 (2D版本)，并带有L2归一化输出"""
    def __init__(self, layers, epsilon=1e-8):
        """
        Args:
            layers (list): 定义网络结构的层节点数列表, e.g., [2, 20, 20, 2]
            epsilon (float): 防止除以零的小常数
        """
        super(PINN, self).__init__()
        #self.activation = nn.SiLU()
        self.activation = nn.SiLU()
        self.epsilon = epsilon
        
        # 构建网络层
        self.layers = nn.ModuleList([nn.Linear(layers[i], layers[i+1]) for i in range(len(layers) - 1)])
        
        # 初始化权重和偏置
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        # 通过隐藏层
        for i in range(len(self.layers) - 1):
            x = self.activation(self.layers[i](x))
        
        # 得到最后一层的原始输出
        raw_output = self.layers[-1](x)
        
        # --- 新增的归一化步骤 ---
        # 计算L2范数 (norm)
        # keepdim=True 确保范数的形状是 (batch_size, 1)，以便于广播除法
        norm = torch.norm(raw_output, p=2, dim=1, keepdim=True)
        
        # 将输出向量归一化
        normalized_output = raw_output / (norm + self.epsilon)
        
        return raw_output

# ==============================================================================
#  2D VTK 和几何处理函数
# ==============================================================================

def read_stl_and_extract_boundary(filename):
    """
    读取STL文件，提取其外边界，并将其作为有序的点列表返回。
    假定几何体在Z=0平面上。
    """
    print(f"读取STL文件并提取外边界: {filename}")
    reader = vtk.vtkSTLReader()
    reader.SetFileName(filename)
    reader.Update()
    polydata = reader.GetOutput()
    if polydata.GetNumberOfPoints() == 0:
        raise IOError(f"无法从 {filename} 读取几何体，或文件为空。")
    print(f"  - STL读取成功: {polydata.GetNumberOfPoints()} 个顶点, {polydata.GetNumberOfCells()} 个三角形。")

    feature_edges = vtk.vtkFeatureEdges()
    feature_edges.SetInputData(polydata)
    feature_edges.BoundaryEdgesOn(); feature_edges.FeatureEdgesOff()
    feature_edges.NonManifoldEdgesOff(); feature_edges.ManifoldEdgesOff()
    feature_edges.Update()
    
    boundary_polydata = feature_edges.GetOutput()
    num_boundary_points = boundary_polydata.GetNumberOfPoints()
    if boundary_polydata.GetNumberOfLines() == 0:
        raise ValueError("在STL几何体中未找到边界边。")
    print(f"  - 边界提取成功: {num_boundary_points} 个边界点, {boundary_polydata.GetNumberOfLines()} 条边界线段。")

    print("  - 正在连接边界线段成有序环路...")
    boundary_points_3d = vtk_to_numpy(boundary_polydata.GetPoints().GetData())
    lines_np = vtk_to_numpy(boundary_polydata.GetLines().GetData()).reshape(-1, 3)[:, 1:]

    adj_map = collections.defaultdict(list)
    for p1, p2 in lines_np:
        adj_map[p1].append(p2); adj_map[p2].append(p1)

    start_node = lines_np[0, 0]
    current_node, prev_node = start_node, -1
    ordered_indices = []
    for _ in range(num_boundary_points):
        ordered_indices.append(current_node)
        neighbors = adj_map[current_node]
        next_node = next((n for n in neighbors if n != prev_node), -1)
        if next_node == -1: raise RuntimeError("边界边无法连接成一个单一的闭合环路。")
        prev_node, current_node = current_node, next_node
        if current_node == start_node: break
    
    if len(ordered_indices) != num_boundary_points:
        print(f"警告: 连接的环路点数 ({len(ordered_indices)}) 与边界点总数 ({num_boundary_points}) 不符。将只使用找到的第一个环路。")

    loop_points_2d = boundary_points_3d[ordered_indices, :2].astype(np.float32)
    print(f"  - 环路连接完成，包含 {len(loop_points_2d)} 个顶点。")
    return loop_points_2d

def ensure_winding_order(points, clockwise=True):
    """确保一个2D多边形环路具有特定的顶点缠绕顺序（顺时针或逆时针）。"""
    closed_points = np.vstack([points, points[0]])
    area = 0.5 * np.sum(closed_points[:-1, 0] * closed_points[1:, 1] - closed_points[1:, 0] * closed_points[:-1, 1])
    is_ccw = area > 0
    if (clockwise and is_ccw) or (not clockwise and not is_ccw):
        print(f"  - 顶点顺序已反转以满足 {'顺时针' if clockwise else '逆时针'} 要求。")
        return points[::-1]
    print(f"  - 顶点顺序已确认为 {'顺时针' if clockwise else '逆时针'}。")
    return points

def normalize_mesh_2d(points):
    """将2D点云归一化到 [-1, 1] 的正方形空间中。"""
    print("开始2D网格归一化...")
    min_bound, max_bound = points.min(axis=0), points.max(axis=0)
    center = (min_bound + max_bound) / 2.0
    max_range = (max_bound - min_bound).max()
    scale = 1.0 if max_range < 1e-9 else 2.0 / max_range
    normalized_points = (points - center) * scale
    print(f"  - 原始包围盒中心: {center}; 归一化缩放因子: {scale:.4f}")
    return normalized_points, center, scale

def create_square_boundary(half_side, points_per_side):
    """
    创建一个以(0,0)为中心、逆时针方向的2D正方形边界点集。
    """
    s = float(half_side)
    n = int(points_per_side)
    print(f"创建半边长为 {s} 的正方形外边界，每边 {n} 个点...")
    bottom_edge = np.stack(np.linspace([-s, -s], [s, -s], n, endpoint=False), axis=0)
    right_edge = np.stack(np.linspace([s, -s], [s, s], n, endpoint=False), axis=0)
    top_edge = np.stack(np.linspace([s, s], [-s, s], n, endpoint=False), axis=0)
    left_edge = np.stack(np.linspace([-s, s], [-s, -s], n, endpoint=False), axis=0)
    points = np.vstack([bottom_edge, right_edge, top_edge, left_edge])
    return points.astype(np.float32)

def get_vertex_normals_from_segments(points, segments):
    """
    为每个顶点和每条线段计算法向量。
    """
    print("为所有边界顶点和线段计算法向量...")
    p1 = points[segments[:, 0]]
    p2 = points[segments[:, 1]]
    tangents = p2 - p1
    segment_normals = -np.stack([tangents[:, 1], -tangents[:, 0]], axis=1)
    norms = np.linalg.norm(segment_normals, axis=1, keepdims=True)
    valid_mask = norms.flatten() > 1e-9
    segment_normals[valid_mask] /= norms[valid_mask]

    vertex_to_segments = collections.defaultdict(list)
    for i, seg in enumerate(segments):
        vertex_to_segments[seg[0]].append(i)
        vertex_to_segments[seg[1]].append(i)

    vertex_normals = np.zeros_like(points, dtype=np.float32)
    for v_idx in range(len(points)):
        if(v_idx>=len(points)/2):
            connected_segment_indices = vertex_to_segments[v_idx]
            if not connected_segment_indices: continue
            avg_normal = np.sum(segment_normals[connected_segment_indices], axis=0)
            norm = np.linalg.norm(avg_normal)
            if norm > 1e-9: avg_normal /= norm
            vertex_normals[v_idx] = avg_normal
        else:
            vertex_normals[v_idx] = (points[v_idx] - points[v_idx+len(points)//2])
            norm = np.linalg.norm(vertex_normals[v_idx])
            if norm > 1e-9: vertex_normals[v_idx] /= norm
        
    
    print("顶点和线段法向量计算完成。")
    return {
        'points': points, 
        'segments': segments, 
        'vertex_normals': vertex_normals.astype(np.float32),
        'segment_normals': segment_normals.astype(np.float32)
    }

