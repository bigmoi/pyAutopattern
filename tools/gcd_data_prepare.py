"""
GarmentCodeData (GCD) 数据预处理工具
=====================================
将 specification.json 批量转换为 PyG Data .pt 文件。

输入: datas/rand_*/rand_*_specification.json
输出: datas/gcd_dataset.pt  (包含 graphs + meta)

Pipeline:
  specification.json
    → Parser (验证 + 提取)
    → Rasterizer (面板顶点/边 → 128×128 填充mask + 轮廓点)
    → Graph Builder (面板=节点, 缝合=边, LPE, cond_struct)
    → torch.save({"graphs": List[Data], "meta": {...}})

用法:
  python tools/gcd_data_prepare.py --json_dir datas --out_path datas/gcd_dataset.pt
  python tools/gcd_data_prepare.py --json_dir datas --out_path datas/gcd_dataset.pt --limit 100
"""

import os
import sys
import json
import argparse
import traceback
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union
from collections import deque, Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np
import torch
from PIL import Image, ImageDraw

try:
    from torch_geometric.data import Data as PyGData
    HAS_PYG = True
except ImportError:
    HAS_PYG = False
    PyGData = None

# ============================================================================
# 0. 全局配置
# ============================================================================

IMAGE_SIZE = 128       # raster 输出分辨率
OVERSAMPLE = 4          # 抗锯齿超采样倍率
PAD_RATIO = 0.06        # 留白比例
LPE_DIM = 8             # 拉普拉斯位置嵌入维度
HOP_K = 3               # 结构特征 hop 数
SIGMA = 1.0             # RBF sigma
SAMPLES_PER_EDGE = 64   # 每条边采样点数（contour 与 edge_segments 共享）

# ---- 固定 semantic 词表 ----
# 按字母序固定 ID，保证 train/val/test 分片间 label 一致。
# 未匹配到的面板归入 "other"（ID 最大）。
SEMANTIC_TYPES = [
    "collar",
    "cuff",
    "hood",
    "other",
    "pant",
    "placket",
    "pocket",
    "skirt",
    "sleeve",
    "torso",
    "waistband",
]
FIXED_SEMANTIC_VOCAB = {name: i for i, name in enumerate(SEMANTIC_TYPES)}
NUM_SEMANTIC_TYPES = len(SEMANTIC_TYPES)

# cond_struct 维度公式：2 + HOP_K + 4 * NUM_SEMANTIC_TYPES
COND_STRUCT_DIM = 2 + HOP_K + 4 * NUM_SEMANTIC_TYPES

# ============================================================================
# 1. 面板名 → semantic_type 解析
# ============================================================================

def parse_semantic_type(panel_name: str) -> Dict[str, str]:
    """
    从 GarmentCodeData 面板名解析语义信息。

    面板名示例:
      right_sleeve_f   → semantic=sleeve, side=right
      left_btorso      → semantic=torso, side=left, position=back
      wb_front         → semantic=waistband, position=front
      skirt_front      → semantic=skirt, position=front
      right_hood       → semantic=hood, side=right
      sl_left_cuff_b   → semantic=cuff, side=left, position=back
      left_ftorso      → semantic=torso, side=left, position=front
    """
    name_lower = panel_name.lower().strip()

    # --- semantic_type ---
    semantic = "other"
    type_keywords = [
        ("sleeve",   "sleeve"),
        ("cuff",     "cuff"),
        ("torso",    "torso"),
        ("bodice",   "torso"),
        ("hood",     "hood"),
        ("collar",   "collar"),
        ("skirt",    "skirt"),
        ("pant",     "pant"),
        ("waistband","waistband"),
        ("wb",       "waistband"),   # wb = waistband
        ("cuff",     "cuff"),
        ("placket",  "placket"),
        ("pocket",   "pocket"),
    ]
    for kw, stype in type_keywords:
        if kw in name_lower:
            semantic = stype
            break

    # --- side ---
    side = "center"
    if "left" in name_lower or name_lower.startswith("l_"):
        side = "left"
    elif "right" in name_lower or name_lower.startswith("r_"):
        side = "right"

    # --- position (front/back) ---
    position = "unknown"
    parts = name_lower.split("_")

    # 后缀检测: ..._f, ..._front
    if parts[-1] == "f" or "front" in name_lower:
        position = "front"
    elif parts[-1] == "b" or "back" in name_lower:
        position = "back"

    # 复合词检测: ftorso, btorso
    if position == "unknown":
        for part in parts:
            if part == "ftorso" or (part.startswith("f") and "torso" in part):
                position = "front"
                break
            elif part == "btorso" or (part.startswith("b") and "torso" in part):
                position = "back"
                break

    return {
        "semantic_type":  semantic,
        "side":           side,
        "position":       position,
        "raw_name":       panel_name,
    }


# ============================================================================
# 2. 贝塞尔/圆弧 采样
# ============================================================================

def sample_edge_points(
    verts: List[List[float]],
    edge: Dict,
    samples: int = SAMPLES_PER_EDGE
) -> np.ndarray:
    """
    将 GarmentCodeData 的一条边采样为均匀点序列。

    支持 curvature.type: None (直线), "line" (直线), "circle", "quadratic", "cubic"
    """
    i0, i1 = edge["endpoints"]
    p0 = np.array(verts[i0], dtype=np.float64)
    p1 = np.array(verts[i1], dtype=np.float64)

    curv = edge.get("curvature", None)

    # 无 curvature 或 type="line" → 直线
    if curv is None:
        ts = np.linspace(0, 1, samples)
        return (1 - ts)[:, None] * p0 + ts[:, None] * p1

    ctype = curv.get("type", "line")
    params = curv.get("params", [])

    if ctype == "line" or len(params) == 0:
        ts = np.linspace(0, 1, samples)
        return (1 - ts)[:, None] * p0 + ts[:, None] * p1

    # 以下处理有参数的曲线类型
    ts = np.linspace(0, 1, samples)

    if ctype == "circle":
        # 圆弧: 根据两端点和半径重建圆心，然后采样
        radius = float(params[0])
        direction = int(params[2]) if len(params) > 2 else 0

        chord = p1 - p0
        chord_len = np.linalg.norm(chord)
        if chord_len < 1e-8 or radius < 1e-8:
            return np.linspace(p0, p1, samples)

        # 半弦长
        half_chord = chord_len / 2.0
        if half_chord > radius:
            # 半径太小，退化为直线
            return np.linspace(p0, p1, samples)

        # 圆心到弦的距离
        dist_to_center = np.sqrt(radius**2 - half_chord**2)

        # 中点
        mid = (p0 + p1) / 2.0
        # 垂直于弦的方向 (direction 0=逆时针/一侧, 1=顺时针/另一侧)
        perp = np.array([-chord[1], chord[0]])
        perp = perp / (np.linalg.norm(perp) + 1e-12)
        if direction == 0:
            perp = -perp

        center = mid + dist_to_center * perp

        # 计算角度
        v0 = p0 - center
        v1 = p1 - center
        angle0 = np.arctan2(v0[1], v0[0])
        angle1 = np.arctan2(v1[1], v1[0])

        # 方向处理
        if direction == 0:  # CCW
            if angle1 < angle0:
                angle1 += 2 * np.pi
        else:  # CW
            if angle1 > angle0:
                angle1 -= 2 * np.pi

        angles = np.linspace(angle0, angle1, samples)
        pts = center + radius * np.column_stack([np.cos(angles), np.sin(angles)])
        return pts

    elif ctype == "quadratic":
        cp = np.array(params[0], dtype=np.float64)
        pts = ((1 - ts)**2)[:, None] * p0 + \
              (2 * (1 - ts) * ts)[:, None] * cp + \
              (ts**2)[:, None] * p1
        return pts

    elif ctype == "cubic":
        cp1 = np.array(params[0], dtype=np.float64)
        cp2 = np.array(params[1], dtype=np.float64)
        pts = ((1 - ts)**3)[:, None] * p0 + \
              (3 * (1 - ts)**2 * ts)[:, None] * cp1 + \
              (3 * (1 - ts) * ts**2)[:, None] * cp2 + \
              (ts**3)[:, None] * p1
        return pts

    else:
        # 未知类型，退化为直线
        return np.linspace(p0, p1, samples)


def extract_panel_contour(
    panel: Dict,
    samples_per_edge: int = SAMPLES_PER_EDGE
) -> np.ndarray:
    """
    从面板的 vertices + edges 提取完整闭合轮廓点序列。
    返回 [M, 2] numpy 数组。

    若 edges 不满足连续性（edge[i].end == edge[i+1].start），
    返回空数组（调用方应判为无效）。
    """
    verts = panel["vertices"]
    edges = panel["edges"]

    # 连续性检查
    for i in range(len(edges)):
        cur_end = edges[i]["endpoints"][1]
        next_start = edges[(i + 1) % len(edges)]["endpoints"][0]
        if cur_end != next_start:
            return np.empty((0, 2))

    all_pts = []
    for e_idx, edge in enumerate(edges):
        pts = sample_edge_points(verts, edge, samples=samples_per_edge)
        if e_idx > 0 and len(all_pts) > 0:
            pts = pts[1:]  # 去重：跳过相邻边的共享顶点
        all_pts.append(pts)

    contour = np.concatenate(all_pts, axis=0)
    return contour


# ============================================================================
# 3. Rasterizer: contour → 128×128 filled mask
# ============================================================================

def rasterize_contour_to_mask(
    contour: np.ndarray,
    out_size: int = IMAGE_SIZE,
    oversample: int = OVERSAMPLE,
    pad_ratio: float = PAD_RATIO,
) -> Tuple[torch.Tensor, float]:
    """
    将 2D 轮廓点填充为抗锯齿二值 mask。

    返回:
      mask:     [1, H, W] float32 tensor, 值域 [0, 1]
      scale:    pixels per physical unit (用于后续物理尺寸还原)
    """
    H = W = out_size
    hi = out_size * oversample
    pad = int(hi * pad_ratio)

    # 计算 bbox
    xs, ys = contour[:, 0], contour[:, 1]
    min_x, max_x = float(xs.min()), float(xs.max())
    min_y, max_y = float(ys.min()), float(ys.max())

    width = max(max_x - min_x, 1e-6)
    height = max(max_y - min_y, 1e-6)

    # 等比缩放
    scale_hi = (hi - 2 * pad) / max(width, height)
    dx = pad + (hi - 2 * pad - width * scale_hi) * 0.5
    dy = pad + (hi - 2 * pad - height * scale_hi) * 0.5

    def transform(p):
        x, y = p
        xx = (x - min_x) * scale_hi + dx
        yy = (max_y - y) * scale_hi + dy  # Y轴翻转
        return (float(xx), float(yy))

    # 高分绘图
    img_hi = Image.new("L", (hi, hi), 0)
    draw = ImageDraw.Draw(img_hi)

    pts = [transform(p) for p in contour]
    if len(pts) >= 3:
        draw.polygon(pts, fill=255, outline=255)

    # 下采样
    img = img_hi.resize((W, H), resample=Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0

    final_scale = scale_hi / oversample
    return torch.from_numpy(arr).unsqueeze(0), final_scale


# ============================================================================
# 4. 图结构特征计算 (LPE + cond_struct)
# ============================================================================

def compute_lpe(adj_matrix: np.ndarray, k: int = LPE_DIM) -> torch.Tensor:
    """拉普拉斯位置嵌入"""
    n = adj_matrix.shape[0]
    if n == 0:
        return torch.zeros((0, k), dtype=torch.float32)

    d = adj_matrix.sum(axis=1)
    eps = 1e-8
    inv_sqrt = np.zeros_like(d, dtype=np.float32)
    mask = d > eps
    inv_sqrt[mask] = 1.0 / np.sqrt(d[mask])

    D_inv_sqrt = np.diag(inv_sqrt)
    I = np.eye(n, dtype=np.float32)
    L = I - D_inv_sqrt @ adj_matrix @ D_inv_sqrt

    evals, evecs = np.linalg.eigh(L)

    valid = np.where(evals > eps)[0]
    if len(valid) == 0:
        return torch.zeros((n, k), dtype=torch.float32)

    take = valid[:k]
    pe = evecs[:, take].astype(np.float32)

    # 符号对齐
    for j in range(pe.shape[1]):
        col = pe[:, j]
        idx = np.argmax(np.abs(col))
        if col[idx] < 0:
            pe[:, j] = -col

    if pe.shape[1] < k:
        pad = np.zeros((n, k - pe.shape[1]), dtype=np.float32)
        pe = np.concatenate([pe, pad], axis=1)

    return torch.from_numpy(pe)


def bfs_all_pairs_shortest_paths(adj: List[List[int]]) -> np.ndarray:
    """无权图全源最短路径 BFS"""
    n = len(adj)
    dist = np.full((n, n), np.inf, dtype=np.float32)
    for s in range(n):
        dist[s, s] = 0.0
        q = deque([s])
        while q:
            u = q.popleft()
            du = dist[s, u]
            for v in adj[u]:
                if dist[s, v] == np.inf:
                    dist[s, v] = du + 1.0
                    q.append(v)
    return dist


def compute_struct_features(
    adj_bin: np.ndarray,
    panel_ids: torch.Tensor,
    num_types: int,
    hop_k: int = HOP_K,
    sigma: float = SIGMA,
) -> Dict[str, torch.Tensor]:
    """
    计算 cond_struct 各组成部分。

    返回字典，包含 deg_norm, self_loop, hop_sizes,
    nei_hist_norm, dist_rbf, type_present_mask, type_counts
    """
    n = adj_bin.shape[0]
    if n == 0:
        d = num_types
        return {
            "deg_norm":          torch.zeros((0, 1)),
            "self_loop":         torch.zeros((0, 1)),
            "hop_sizes":         torch.zeros((0, hop_k)),
            "nei_hist_norm":     torch.zeros((0, d)),
            "dist_rbf":          torch.zeros((0, d)),
            "type_present_mask": torch.zeros((d,)),
            "type_counts":       torch.zeros((d,)),
        }

    y_np = panel_ids.detach().cpu().numpy().astype(np.int64)

    # adjacency list
    adj_list = [list(np.where(adj_bin[i] > 0)[0]) for i in range(n)]

    # degree + self-loop
    deg = adj_bin.sum(axis=1).astype(np.float32)
    deg_norm = deg / (deg.max() + 1e-6)
    self_loop = np.zeros((n,), dtype=np.float32)  # GCD 数据通常无自环
    self_loop_norm = self_loop / (self_loop.max() + 1e-6) if self_loop.max() > 0 else self_loop

    # neighbor histogram
    nei_hist = np.zeros((n, num_types), dtype=np.float32)
    for i in range(n):
        for j in adj_list[i]:
            t = y_np[j]
            if 0 <= t < num_types:
                nei_hist[i, t] += 1.0
    nei_hist_norm = nei_hist / (deg[:, None] + 1e-6)

    # all-pairs shortest paths
    dist = bfs_all_pairs_shortest_paths(adj_list)
    finite = dist[np.isfinite(dist)]
    diameter = float(finite.max()) if finite.size > 0 else 1.0
    diameter = max(diameter, 1.0)

    # hop sizes
    hop_sizes = np.zeros((n, hop_k), dtype=np.float32)
    for r in range(1, hop_k + 1):
        hop_sizes[:, r - 1] = (dist == float(r)).sum(axis=1).astype(np.float32)

    # type counts / mask
    type_counts = np.zeros((num_types,), dtype=np.float32)
    for t in y_np:
        if 0 <= t < num_types:
            type_counts[t] += 1.0
    type_present_mask = (type_counts > 0).astype(np.float32)

    # min dist to each type (RBF)
    fill_d = diameter + 1.0
    min_dist = np.full((n, num_types), fill_d, dtype=np.float32)
    for t in range(num_types):
        idx = np.where(y_np == t)[0]
        if idx.size == 0:
            continue
        dmin = np.min(dist[:, idx], axis=1)
        dmin[~np.isfinite(dmin)] = fill_d
        min_dist[:, t] = dmin.astype(np.float32)
    dist_rbf = np.exp(-min_dist / max(sigma, 1e-6)).astype(np.float32)

    return {
        "deg_norm":          torch.from_numpy(deg_norm).unsqueeze(1),
        "self_loop":         torch.from_numpy(self_loop_norm).unsqueeze(1),
        "hop_sizes":         torch.from_numpy(hop_sizes),
        "nei_hist_norm":     torch.from_numpy(nei_hist_norm),
        "dist_rbf":          torch.from_numpy(dist_rbf),
        "type_present_mask": torch.from_numpy(type_present_mask),
        "type_counts":       torch.from_numpy(type_counts),
    }


# ============================================================================
# 5. 主解析器: specification.json → GarmentSample
# ============================================================================

@dataclass
class PanelData:
    """单块版片数据 (双表示)"""
    panel_id: int                    # 节点索引
    panel_name: str                  # 原始面板名
    semantic_type: int               # semantic_type ID
    semantic_type_str: str           # semantic_type 字符串
    side: str                        # left/right/center
    position: str                    # front/back/unknown
    # --- Raster 表示 ---
    raster_mask: torch.Tensor        # [1, 128, 128]
    physical_scale: float            # pixels per cm
    # --- Vector 表示 ---
    contour_pts: np.ndarray          # [M, 2]  原始轮廓点
    edge_segments: List[Dict]        # 每条轮廓边的起止索引和stitch标签
    # --- 几何统计 ---
    area: float
    perimeter: float


@dataclass
class GarmentSample:
    """单件服装的完整数据"""
    garment_id: str
    panels: List[PanelData]
    stitch_pairs: List[Tuple[int, int, int, int]]  # (panel_i, edge_j, panel_k, edge_l)
    edge_index: torch.Tensor         # [2, E]
    is_valid: bool
    validation_errors: List[str] = field(default_factory=list)


def parse_garment(json_path: str,
                  semantic_vocab: Dict[str, int],
                  sample_id: str = "") -> GarmentSample:
    """
    解析单个 specification.json → GarmentSample。

    Args:
        json_path:         JSON 文件路径
        semantic_vocab:    固定 semantic_type → id 映射（应传入 FIXED_SEMANTIC_VOCAB）
        sample_id:         可选的样本标识符
    """
    errors = []

    # --- 加载 JSON ---
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            obj = json.load(f)
    except Exception as e:
        return GarmentSample(
            garment_id=sample_id, panels=[], stitch_pairs=[],
            edge_index=torch.empty((2, 0), dtype=torch.long),
            is_valid=False, validation_errors=[f"JSON parse error: {e}"]
        )

    pattern = obj.get("pattern", {})
    panels_dict = pattern.get("panels", {})
    stitches = pattern.get("stitches", [])
    panel_order = pattern.get("panel_order", list(panels_dict.keys()))
    props = obj.get("properties", {})
    units_per_meter = props.get("units_in_meter", 100)

    if not panels_dict:
        errors.append("No panels found")
        return GarmentSample(
            garment_id=sample_id, panels=[], stitch_pairs=[],
            edge_index=torch.empty((2, 0), dtype=torch.long),
            is_valid=False, validation_errors=errors
        )

    # --- 建立 panel_name → index 映射 ---
    ordered_names = [n for n in panel_order if n in panels_dict]
    # 追加未出现在 panel_order 中的面板
    for name in panels_dict:
        if name not in ordered_names:
            ordered_names.append(name)

    name_to_idx = {name: i for i, name in enumerate(ordered_names)}

    # --- 解析每个面板 ---
    panels: List[PanelData] = []

    for panel_name in ordered_names:
        pdata = panels_dict[panel_name]
        verts = pdata.get("vertices", [])
        edges = pdata.get("edges", [])

        if len(verts) < 3:
            panels.append(None)  # placeholder
            errors.append(f"Panel '{panel_name}' has <3 vertices, skipped")
            continue

        # 提取轮廓
        try:
            contour = extract_panel_contour(pdata, samples_per_edge=SAMPLES_PER_EDGE)
        except Exception as e:
            panels.append(None)
            errors.append(f"Panel '{panel_name}' contour extraction failed: {e}")
            continue

        if len(contour) < 3:
            panels.append(None)
            errors.append(f"Panel '{panel_name}' contour too short ({len(contour)} pts)")
            continue

        # Rasterize
        try:
            mask, scale = rasterize_contour_to_mask(contour)
        except Exception as e:
            panels.append(None)
            errors.append(f"Panel '{panel_name}' rasterize failed: {e}")
            continue

        # 语义解析（使用固定词表）
        sem_info = parse_semantic_type(panel_name)
        stype_str = sem_info["semantic_type"]
        if stype_str not in semantic_vocab:
            # 未匹配 → 归入 "other"
            stype_str = "other"
        stype_id = semantic_vocab[stype_str]

        # 几何统计（物理单位转换）
        unit_to_cm = 100.0 / units_per_meter  # 例: units_in_meter=100 → 1.0 (cm)
        area_raw = float(mask.sum().item()) / (scale ** 2)
        area = area_raw * (unit_to_cm ** 2)
        perimeter_raw = float(np.sum(np.sqrt(np.sum(np.diff(contour, axis=0)**2, axis=1))))
        perimeter_raw += float(np.linalg.norm(contour[-1] - contour[0]))
        perimeter = perimeter_raw * unit_to_cm
        # scale 统一为 pixels_per_cm
        scale_px_per_cm = scale / unit_to_cm

        # 边分段信息（必须与 extract_panel_contour 的去重逻辑严格一致）
        edge_segments = []
        vert_idx = 0
        for e_idx, edge in enumerate(edges):
            pts = sample_edge_points(verts, edge, samples=SAMPLES_PER_EDGE)

            # 第一条边保留全部点，后续边跳过共享首点
            if e_idx == 0:
                n_pts = len(pts)
            else:
                n_pts = max(len(pts) - 1, 1)

            edge_segments.append({
                "edge_idx": e_idx,
                "label": edge.get("label", ""),
                "point_start": vert_idx,
                "point_end": vert_idx + n_pts,   # exclusive
            })
            vert_idx += n_pts

        # 强校验：分段长度之和必须等于 contour 长度
        if vert_idx != len(contour):
            panels.append(None)
            errors.append(
                f"Panel '{panel_name}' edge_segments length mismatch: "
                f"segments={vert_idx}, contour={len(contour)}"
            )
            continue

        panels.append(PanelData(
            panel_id=name_to_idx[panel_name],
            panel_name=panel_name,
            semantic_type=stype_id,
            semantic_type_str=stype_str,
            side=sem_info["side"],
            position=sem_info["position"],
            raster_mask=mask,
            physical_scale=scale_px_per_cm,    # pixels per cm
            contour_pts=contour,
            edge_segments=edge_segments,
            area=area,
            perimeter=perimeter,
        ))

    # --- 解析 stitches → stitch_pairs + edge_index ---
    stitch_pairs = []
    graph_edges = set()

    for st in stitches:
        if not isinstance(st, list) or len(st) != 2:
            continue
        try:
            a = st[0]
            b = st[1]
            pname_a, eidx_a = a["panel"], a["edge"]
            pname_b, eidx_b = b["panel"], b["edge"]

            # 校验 panel name
            if pname_a not in name_to_idx or pname_b not in name_to_idx:
                errors.append(f"Stitch references unknown panel: {pname_a} or {pname_b}")
                continue
            # 校验 edge index
            if pname_a not in panels_dict or pname_b not in panels_dict:
                continue
            edges_a = panels_dict[pname_a].get("edges", [])
            edges_b = panels_dict[pname_b].get("edges", [])
            if not (isinstance(eidx_a, int) and 0 <= eidx_a < len(edges_a)):
                errors.append(f"Invalid stitch edge ref: {pname_a}[{eidx_a}] (max {len(edges_a)-1})")
                continue
            if not (isinstance(eidx_b, int) and 0 <= eidx_b < len(edges_b)):
                errors.append(f"Invalid stitch edge ref: {pname_b}[{eidx_b}] (max {len(edges_b)-1})")
                continue

            pi = name_to_idx[pname_a]
            pj = name_to_idx[pname_b]

            stitch_pairs.append((pi, eidx_a, pj, eidx_b))
            # 无向边（去重）
            if pi != pj:
                graph_edges.add((min(pi, pj), max(pi, pj)))
        except (KeyError, IndexError):
            continue

    # 构建 edge_index
    if graph_edges:
        edge_list = list(graph_edges)
        # 双向
        edge_list_bi = edge_list + [(v, u) for (u, v) in edge_list]
        edge_index = torch.tensor(edge_list_bi, dtype=torch.long).t().contiguous()
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)

    # --- 验证 ---
    valid_panels = [p for p in panels if p is not None]
    failed_count = len(panels) - len(valid_panels)

    # 策略：任何 panel 失败 → 整件衣服丢弃
    # 原因：stitch_pairs 和 edge_index 使用原始 panel index，
    # 如果过滤掉失败的 panel，索引会错位，导致边映射到错误的节点。
    if failed_count > 0:
        errors.append(
            f"{failed_count}/{len(panels)} panels failed → discarding garment "
            f"(to prevent stitch/edge index mismatch)"
        )
        return GarmentSample(
            garment_id=sample_id or os.path.splitext(os.path.basename(json_path))[0],
            panels=[],
            stitch_pairs=[],
            edge_index=torch.empty((2, 0), dtype=torch.long),
            is_valid=False,
            validation_errors=errors,
        )

    if len(valid_panels) == 0:
        errors.append("No valid panels after parsing")
        return GarmentSample(
            garment_id=sample_id or os.path.splitext(os.path.basename(json_path))[0],
            panels=[],
            stitch_pairs=[],
            edge_index=torch.empty((2, 0), dtype=torch.long),
            is_valid=False,
            validation_errors=errors,
        )

    # 检查 stitch 引用的面板ID是否有效（此处 valid_panels 已全部成功，仅作防御）
    valid_ids = set(p.panel_id for p in valid_panels)
    for (pi, _, pj, _) in stitch_pairs:
        if pi not in valid_ids:
            errors.append(f"Stitch references invalid panel {pi}")
        if pj not in valid_ids:
            errors.append(f"Stitch references invalid panel {pj}")

    is_valid = len(valid_panels) > 0 and not any(
        "No valid panels" in e or "No panels found" in e
        for e in errors
    )

    return GarmentSample(
        garment_id=sample_id or os.path.splitext(os.path.basename(json_path))[0],
        panels=valid_panels,
        stitch_pairs=stitch_pairs,
        edge_index=edge_index,
        is_valid=is_valid,
        validation_errors=errors,
    )


# ============================================================================
# 6. GarmentSample → PyG Data 转换
# ============================================================================

def garment_to_graph_dict(
    sample: GarmentSample,
) -> dict:
    """
    将 GarmentSample 转为纯字典格式（可被 torch.save 安全序列化）。
    num_types 和 cond_struct_dim 由全局常量 NUM_SEMANTIC_TYPES / COND_STRUCT_DIM 决定。
    """
    num_types = NUM_SEMANTIC_TYPES
    N = len(sample.panels)

    # 收集节点特征
    masks = []
    contours = []
    semantic_ids = []
    raw_names = []
    scales_list = []

    for p in sample.panels:
        masks.append(p.raster_mask)
        contours.append(p.contour_pts)
        semantic_ids.append(p.semantic_type)
        raw_names.append(p.panel_name)
        scales_list.append(p.physical_scale)

    if N == 0:
        return {
            "x": torch.zeros((0, 1, IMAGE_SIZE, IMAGE_SIZE)),
            "edge_index": torch.empty((2, 0), dtype=torch.long),
            "y": torch.zeros((0,), dtype=torch.long),
            "LPE": torch.zeros((0, LPE_DIM)),
            "scales": torch.zeros((0, 1)),
            "cond_struct": torch.zeros((0, COND_STRUCT_DIM)),
            "panel_names": [],
            "panel_edge_counts": [],
            "file_name": sample.garment_id,
            "stitch_pairs": [],
            "num_nodes": 0,
        }

    x = torch.stack(masks, dim=0).to(torch.float32)          # [N, 1, H, W]
    y = torch.tensor(semantic_ids, dtype=torch.long)          # [N]
    scales = torch.tensor(scales_list, dtype=torch.float32).unsqueeze(1)  # [N, 1]

    # 邻接矩阵 (用于 LPE)
    A = np.zeros((N, N), dtype=np.float32)
    if sample.edge_index.numel() > 0:
        src, dst = sample.edge_index
        for u, v in zip(src.tolist(), dst.tolist()):
            if 0 <= u < N and 0 <= v < N:
                A[u, v] = 1.0
                A[v, u] = 1.0

    # LPE
    LPE = compute_lpe(A, k=LPE_DIM)

    # cond_struct
    A_bin = (A > 0).astype(np.float32)
    feats = compute_struct_features(A_bin, y, num_types, hop_k=HOP_K, sigma=SIGMA)

    # 拼接 cond_struct
    n = N
    type_mask = feats["type_present_mask"].unsqueeze(0).expand(n, -1)
    type_counts = feats["type_counts"].unsqueeze(0).expand(n, -1)
    cond_struct = torch.cat([
        feats["deg_norm"],
        feats["self_loop"],
        feats["hop_sizes"],
        feats["nei_hist_norm"],
        feats["dist_rbf"],
        type_mask,
        type_counts,
    ], dim=1)  # [N, 1+1+K+4*num_types]

    # 收集 panel_edge_counts
    panel_edge_counts = [len(p.edge_segments) for p in sample.panels]

    # 构建字典（与 PyG Data 接口兼容）
    gdict = {
        "x": x,
        "edge_index": sample.edge_index,
        "y": y,
        "LPE": LPE,
        "scales": scales,
        "deg_norm": feats["deg_norm"],
        "self_loop": feats["self_loop"],
        "hop_sizes": feats["hop_sizes"],
        "nei_hist_norm": feats["nei_hist_norm"],
        "dist_rbf": feats["dist_rbf"],
        "type_present_mask": feats["type_present_mask"],
        "type_counts": feats["type_counts"],
        "cond_struct": cond_struct,
        "panel_names": raw_names,
        "panel_edge_counts": panel_edge_counts,
        "file_name": sample.garment_id,
        "stitch_pairs": sample.stitch_pairs,
        "num_nodes": N,
    }
    return gdict


# ============================================================================
# 7. 批量处理主函数
# ============================================================================

def batch_process(
    json_dir: str,
    out_path: str,
    limit: int = 0,
    skip_errors: bool = True,
) -> None:
    """
    批量处理目录下所有 specification.json 文件。
    """
    # 扫描文件
    pattern = os.path.join(json_dir, "rand_*", "rand_*_specification.json")
    import glob
    json_files = sorted(glob.glob(pattern))

    if not json_files:
        raise FileNotFoundError(f"No files matching: {pattern}")

    if limit > 0:
        json_files = json_files[:limit]

    print(f"Found {len(json_files)} specification.json files")

    # 全局词表（固定，保证 train/val/test 分片间 ID 一致）
    semantic_vocab = FIXED_SEMANTIC_VOCAB.copy()

    # 解析所有文件
    print("\n[Phase 1] Parsing JSON files...")
    samples: List[GarmentSample] = []
    stats = Counter()
    error_types = Counter()

    for i, jf in enumerate(json_files):
        sid = os.path.basename(os.path.dirname(jf))
        sample = parse_garment(jf, semantic_vocab, sample_id=sid)

        if sample.is_valid:
            samples.append(sample)
            stats["valid"] += 1
            n = len(sample.panels)
            stats[f"panels_{min(n//5*5, 30)}+"] += 1
            stats["total_panels"] += n
            stats["total_stitches"] += len(sample.stitch_pairs)
        else:
            stats["invalid"] += 1
            # 分类错误原因
            for e in sample.validation_errors:
                if "panels failed" in e:
                    error_types["panel_parse_failed"] += 1
                elif "JSON parse error" in e:
                    error_types["json_parse_error"] += 1
                elif "Invalid stitch" in e:
                    error_types["invalid_stitch_ref"] += 1
                elif "No panels found" in e:
                    error_types["no_panels"] += 1
                elif "No valid panels" in e:
                    error_types["no_valid_panels"] += 1
                else:
                    error_types["other"] += 1
            if not skip_errors:
                print(f"  [{sid}] INVALID: {'; '.join(sample.validation_errors)}")

        if (i + 1) % 500 == 0:
            print(f"  Processed {i+1}/{len(json_files)}... valid={stats['valid']}, invalid={stats['invalid']}")

    print(f"\n  Done: {stats['valid']} valid, {stats['invalid']} invalid")
    print(f"  Fixed vocabulary: {len(semantic_vocab)} types")
    if stats['invalid'] > 0:
        print(f"  Invalid breakdown: {dict(error_types)}")

    if stats['valid'] == 0:
        raise RuntimeError("No valid samples found!")

    # 转换为 graph dicts
    print(f"\n[Phase 2] Converting to graph dicts...")
    graphs: List[dict] = []

    for i, sample in enumerate(samples):
        try:
            data = garment_to_graph_dict(sample)
            graphs.append(data)
        except Exception as e:
            stats["convert_failed"] += 1
            if not skip_errors:
                traceback.print_exc()

        if (i + 1) % 500 == 0:
            print(f"  Converted {i+1}/{len(samples)}...")

    print(f"  Done: {len(graphs)} graphs converted ({stats.get('convert_failed', 0)} failed)")

    # 构建 meta
    meta = {
        "dataset": "GarmentCodeData",
        "image_size": IMAGE_SIZE,
        "oversample": OVERSAMPLE,
        "lpe_dim": LPE_DIM,
        "hop_k": HOP_K,
        "sigma": SIGMA,
        "num_graphs": len(graphs),
        "num_types": NUM_SEMANTIC_TYPES,
        "cond_struct_dim": COND_STRUCT_DIM,
        "scale_unit": "pixels_per_cm",
        "semantic_vocab": dict(semantic_vocab),
        "id2semantic": SEMANTIC_TYPES,
        "stats": dict(stats),
    }

    # 保存
    out_dir = os.path.dirname(out_path) or "."
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n[Phase 3] Saving to {out_path}...")
    torch.save({"graphs": graphs, "meta": meta}, out_path)

    # 打印统计
    print(f"\n{'='*60}")
    print(f"Dataset saved: {out_path}")
    print(f"  Total garments:   {len(graphs)}")
    print(f"  Semantic types:   {NUM_SEMANTIC_TYPES} (fixed)")
    for stype in SEMANTIC_TYPES:
        print(f"    [{FIXED_SEMANTIC_VOCAB[stype]}] {stype}")
    print(f"  cond_struct dim:  {COND_STRUCT_DIM}")
    print(f"  scale unit:       pixels_per_cm")
    print(f"  Avg panels/garment: {stats['total_panels']/max(stats['valid'],1):.1f}")
    print(f"  Avg stitches/garment: {stats['total_stitches']/max(stats['valid'],1):.1f}")
    if stats['invalid'] > 0:
        print(f"  Invalid: {stats['invalid']}")
        print(f"  Invalid breakdown: {dict(error_types)}")
    print(f"{'='*60}")


# ============================================================================
# 8. 验证/数据质量检查工具
# ============================================================================

def validate_dataset(pt_path: str) -> None:
    """加载并验证已生成的 .pt 数据集"""
    print(f"Loading {pt_path}...")
    obj = torch.load(pt_path, map_location="cpu", weights_only=False)
    graphs = obj["graphs"]
    meta = obj["meta"]

    print(f"\nDataset: {meta.get('dataset', 'unknown')}")
    print(f"Graphs: {len(graphs)}")
    print(f"Semantic types: {meta['num_types']} (cond_struct_dim={meta.get('cond_struct_dim', '?')})")

    # 统计
    panel_counts = []
    stitch_counts = []
    mask_empty = 0
    mask_broken = 0
    total_panels = 0
    shape_errors = 0
    edge_errors = 0
    finite_errors = 0
    stitch_ref_errors = 0

    expected_cond_dim = meta.get("cond_struct_dim", COND_STRUCT_DIM)

    for g in graphs:
        n = g["x"].shape[0]
        panel_counts.append(n)
        stitch_counts.append(len(g.get("stitch_pairs", [])))
        total_panels += n

        # 形状检查
        if g["x"].shape != (n, 1, IMAGE_SIZE, IMAGE_SIZE):
            shape_errors += 1
        if g["y"].shape != (n,):
            shape_errors += 1
        if g["LPE"].shape != (n, LPE_DIM):
            shape_errors += 1
        if g["cond_struct"].shape != (n, expected_cond_dim):
            shape_errors += 1
        if g["scales"].shape != (n, 1):
            shape_errors += 1

        # 值检查
        if not (torch.isfinite(g["x"]).all() and torch.isfinite(g["LPE"]).all()
                and torch.isfinite(g["cond_struct"]).all() and torch.isfinite(g["scales"]).all()):
            finite_errors += 1

        # 标签范围检查
        if n > 0:
            if int(g["y"].min()) < 0 or int(g["y"].max()) >= meta["num_types"]:
                shape_errors += 1

        # 边索引范围检查
        if g["edge_index"].numel() > 0:
            if g["edge_index"].shape[0] != 2:
                edge_errors += 1
            elif int(g["edge_index"].min()) < 0 or int(g["edge_index"].max()) >= n:
                edge_errors += 1

        # stitch 引用校验（如果有 panel_edge_counts）
        pec = g.get("panel_edge_counts", None)
        if pec is not None:
            for pi, ej, pj, el in g.get("stitch_pairs", []):
                if not (0 <= pi < n and 0 <= pj < n):
                    stitch_ref_errors += 1
                elif not (0 <= ej < pec[pi] and 0 <= el < pec[pj]):
                    stitch_ref_errors += 1

        # 空/破损 mask
        for i in range(n):
            mask = g["x"][i]
            val = mask.sum().item()
            if val < 10:
                mask_empty += 1
            elif val > mask.numel() * 0.99:
                mask_broken += 1

    print(f"\nPanel count: min={min(panel_counts)}, max={max(panel_counts)}, "
          f"mean={np.mean(panel_counts):.1f}, median={np.median(panel_counts):.0f}")
    print(f"Stitch count: min={min(stitch_counts)}, max={max(stitch_counts)}, "
          f"mean={np.mean(stitch_counts):.1f}")
    print(f"Total panels: {total_panels}")
    print(f"Empty masks: {mask_empty} ({100*mask_empty/max(total_panels,1):.2f}%)")
    print(f"Broken masks: {mask_broken} ({100*mask_broken/max(total_panels,1):.2f}%)")

    if shape_errors:
        print(f"[WARN] Shape errors: {shape_errors}")
    if edge_errors:
        print(f"[WARN] Edge index errors: {edge_errors}")
    if finite_errors:
        print(f"[WARN] Finite value errors: {finite_errors}")
    if stitch_ref_errors:
        print(f"[WARN] Stitch ref errors: {stitch_ref_errors}")

    # 检查第一个图
    if graphs:
        g0 = graphs[0]
        print(f"\nExample graph:")
        print(f"  Nodes: {g0['x'].shape[0]}")
        print(f"  Image shape: {g0['x'].shape[1:]}")
        print(f"  Edges: {g0['edge_index'].shape[1]}")
        print(f"  LPE shape: {g0['LPE'].shape}")
        print(f"  cond_struct shape: {g0['cond_struct'].shape}")
        print(f"  Panel names: {g0['panel_names'][:5]}...")
        if g0.get('panel_edge_counts'):
            print(f"  Edge counts: {g0['panel_edge_counts']}")


# ============================================================================
# 9. 工具：graph dict ↔ PyG Data 转换
# ============================================================================

def graph_dict_to_pyg_data(gdict: dict):
    """
    将 graph_dict 转换为 PyG Data 对象（需要安装 torch_geometric）。
    属性访问兼容现有 Dataset 类 (garment_graph_Dataset, pyg_wholegraph_dataset 等)。
    """
    if not HAS_PYG:
        raise ImportError("torch_geometric required. Install: pip install torch_geometric")

    data = PyGData(
        x=gdict["x"],
        edge_index=gdict["edge_index"],
        y=gdict["y"],
    )
    # 必需的额外属性
    data.LPE = gdict["LPE"]
    data.scales = gdict["scales"]
    data.cond_struct = gdict["cond_struct"]
    data.deg_norm = gdict["deg_norm"]
    data.self_loop = gdict["self_loop"]
    data.hop_sizes = gdict["hop_sizes"]
    data.nei_hist_norm = gdict["nei_hist_norm"]
    data.dist_rbf = gdict["dist_rbf"]
    data.type_present_mask = gdict["type_present_mask"]
    data.type_counts = gdict["type_counts"]
    # 元数据
    data.panel_names = gdict["panel_names"]
    data.panel_edge_counts = gdict.get("panel_edge_counts", [])
    data.file_name = gdict["file_name"]
    data.stitch_pairs = gdict["stitch_pairs"]
    data.num_nodes = gdict["num_nodes"]
    # 兼容性：设置 image 属性（部分 Dataset 类期望）
    data.image = gdict["x"]
    data.labelid = gdict["y"]
    return data


class GCDDatasetWrapper:
    """
    包装 .pt 文件，使其兼容现有 DInterface / Dataset 类。

    用法:
        wrapper = GCDDatasetWrapper("datas/gcd_dataset.pt")
        # 直接当 Dataset 用
        for sample in wrapper:
            ...
        # 或转为 PyG Data 列表
        pyg_graphs = wrapper.to_pyg_list()
    """
    def __init__(self, pt_path: str, convert_to_pyg: bool = None):
        """
        Args:
            pt_path:         .pt 文件路径
            convert_to_pyg:  是否自动转为 PyG Data（None=自动检测 PyG 是否可用）
        """
        obj = torch.load(pt_path, map_location="cpu", weights_only=False)
        self.graphs = obj["graphs"]
        self.meta = obj["meta"]

        if convert_to_pyg is None:
            convert_to_pyg = HAS_PYG

        if convert_to_pyg:
            if not HAS_PYG:
                print("[WARN] torch_geometric not installed, keeping dict format")
            else:
                self.graphs = [graph_dict_to_pyg_data(g) for g in self.graphs]

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        return self.graphs[idx]

    def to_pyg_list(self):
        """返回 PyG Data 列表"""
        if len(self.graphs) == 0:
            return []
        if HAS_PYG and not isinstance(self.graphs[0], PyGData):
            return [graph_dict_to_pyg_data(g) for g in self.graphs]
        return self.graphs


# ============================================================================
# 10. CLI
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GarmentCodeData → PyG Data 预处理工具")
    parser.add_argument("--json_dir", type=str, default="datas",
                        help="specification.json 所在目录")
    parser.add_argument("--out_path", type=str, default="datas/gcd_dataset.pt",
                        help="输出 .pt 文件路径")
    parser.add_argument("--limit", type=int, default=0,
                        help="限制处理文件数 (0=全部)")
    parser.add_argument("--validate", type=str, default="",
                        help="验证已有 .pt 文件 (不处理新数据)")
    parser.add_argument("--to_pyg", action="store_true",
                        help="输出 PyG Data 对象（训练就绪），否则输出纯 dict")
    parser.add_argument("--no_skip_errors", action="store_true",
                        help="打印所有错误详情")
    args = parser.parse_args()

    if args.validate:
        validate_dataset(args.validate)
    else:
        batch_process(
            json_dir=args.json_dir,
            out_path=args.out_path,
            limit=args.limit,
            skip_errors=not args.no_skip_errors,
        )
        # 可选：原地转为 PyG 格式
        if args.to_pyg:
            if not HAS_PYG:
                print("[ERROR] --to_pyg requires torch_geometric. Install: pip install torch_geometric")
                sys.exit(1)
            print(f"\n[Phase 4] Converting to PyG Data format...")
            obj = torch.load(args.out_path, map_location="cpu", weights_only=False)
            pyg_graphs = [graph_dict_to_pyg_data(g) for g in obj["graphs"]]
            obj["graphs"] = pyg_graphs
            obj["meta"]["format"] = "PyGData"
            torch.save(obj, args.out_path)
            print(f"  Saved {len(pyg_graphs)} PyG Data graphs to {args.out_path}")
