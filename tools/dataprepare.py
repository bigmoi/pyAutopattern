import os
import json
from typing import Dict, List, Tuple, Any

import numpy as np
from PIL import Image, ImageDraw

import torch
from torch_geometric.data import Data
from collections import deque

# =========================
# 1) 几何采样：把 controlPoints 变成轮廓点序列
# =========================

def _to_xy(pt: List[float]) -> Tuple[float, float]:
    """controlPoints 可能是 [x,y] 或 [x,y,z]，统一取前两维。"""
    return float(pt[0]), float(pt[1])


def _sample_line(p0, p1, n: int) -> List[Tuple[float, float]]:
    ts = np.linspace(0.0, 1.0, n)
    p0 = np.array(p0, dtype=np.float32)
    p1 = np.array(p1, dtype=np.float32)
    pts = (1 - ts)[:, None] * p0 + ts[:, None] * p1
    return [tuple(x) for x in pts]


def _sample_quadratic_bezier(p0, p1, p2, n: int) -> List[Tuple[float, float]]:
    ts = np.linspace(0.0, 1.0, n, dtype=np.float32)
    p0 = np.array(p0, dtype=np.float32)
    p1 = np.array(p1, dtype=np.float32)
    p2 = np.array(p2, dtype=np.float32)

    pts = ((1 - ts) ** 2)[:, None] * p0 + (2 * (1 - ts) * ts)[:, None] * p1 + (ts ** 2)[:, None] * p2
    return [tuple(x) for x in pts]


def _sample_cubic_bezier(p0, p1, p2, p3, n: int) -> List[Tuple[float, float]]:
    ts = np.linspace(0.0, 1.0, n, dtype=np.float32)
    p0 = np.array(p0, dtype=np.float32)
    p1 = np.array(p1, dtype=np.float32)
    p2 = np.array(p2, dtype=np.float32)
    p3 = np.array(p3, dtype=np.float32)

    pts = ((1 - ts) ** 3)[:, None] * p0 \
          + (3 * (1 - ts) ** 2 * ts)[:, None] * p1 \
          + (3 * (1 - ts) * ts ** 2)[:, None] * p2 \
          + (ts ** 3)[:, None] * p3
    return [tuple(x) for x in pts]


def _polyline_uniform_sample(points: List[Tuple[float, float]], n: int) -> List[Tuple[float, float]]:
    """
    将折线按弧长均匀采样 n 个点。
    对于 controlPoints 数量 > 4 的情况（通常就是折线/采样点序列）
    """
    if len(points) <= 1:
        return points

    pts = np.array(points, dtype=np.float32)
    seg = pts[1:] - pts[:-1]
    seg_len = np.sqrt((seg ** 2).sum(axis=1))
    total = float(seg_len.sum())

    # 退化情况：所有点一样
    if total < 1e-8:
        return [tuple(points[0])] * n       #type: ignore

    cum = np.concatenate([[0.0], np.cumsum(seg_len)])  # 长度 len(points)
    target = np.linspace(0.0, total, n, dtype=np.float32)

    out = []
    j = 0
    for s in target:
        # 找到 cum[j] <= s <= cum[j+1]
        while j + 1 < len(cum) and cum[j + 1] < s:
            j += 1
        if j + 1 >= len(cum):
            out.append(tuple(pts[-1]))
            continue

        t = (s - cum[j]) / (cum[j + 1] - cum[j] + 1e-12)
        p = (1 - t) * pts[j] + t * pts[j + 1]
        out.append(tuple(p))
    return out


def sample_edge_points(control_points: List[List[float]], samples_per_edge: int = 32) -> List[Tuple[float, float]]:
    """
    将一条边（edge.controlPoints）采样为点序列（用于画轮廓）。
      - 2点：直线
      - 3点：二次 Bezier
      - 4点：三次 Bezier
      - >4：当作折线/采样点序列，按弧长均匀采样
    """
    cps = [_to_xy(p) for p in control_points]
    m = len(cps)

    if m == 2:
        return _sample_line(cps[0], cps[1], samples_per_edge)
    elif m == 3:
        return _sample_quadratic_bezier(cps[0], cps[1], cps[2], samples_per_edge)
    elif m == 4:
        return _sample_cubic_bezier(cps[0], cps[1], cps[2], cps[3], samples_per_edge)
    else:
        # m > 4：折线/采样点序列，统一采样成 samples_per_edge 个点（保证每条边贡献相近的点密度）
        return _polyline_uniform_sample(cps, samples_per_edge)


def extract_panel_loops(panel: Dict[str, Any], samples_per_edge: int = 32) -> List[List[Tuple[float, float]]]:
    """
    从一个 panel 提取所有轮廓环（seqEdges 可能有多个环）。
    返回：loops_points，list of loop，每个 loop 是点序列 [(x,y), ...]
    """
    loops = []
    for seq in panel.get("seqEdges", []):
        edges = seq.get("edges", [])
        loop_pts: List[Tuple[float, float]] = []
        for e in edges:
            cp = e.get("controlPoints", [])
            pts = sample_edge_points(cp, samples_per_edge=samples_per_edge)
            if len(loop_pts) > 0 and len(pts) > 0:
                # 防止边与边连接处重复点：去掉新边的第一个点
                pts = pts[1:]
            loop_pts.extend(pts)
        if len(loop_pts) >= 2:
            loops.append(loop_pts)
    return loops


# =========================
# 2) 轮廓点 -> 灰度图（抗锯齿）
# =========================

def rasterize_loops_to_grayscale(
    loops: List[List[Tuple[float, float]]],
    out_size: int = 128,
    oversample: int = 4,
    pad_ratio: float = 0.06,
) -> Tuple[torch.Tensor, float]:
    """
    ！！！注意 这个函数只产生轮廓线，不填充内部。需要填充使用 rasterize_loops_to_filled_mask。
    将多个轮廓环 rasterize 成一张灰度图（轮廓为白，背景黑） 
    采用 oversample + downsample 方式产生抗锯齿灰度边缘。

    返回：(Tensor [1, H, W], scale_factor)
          scale_factor: 在最终输出图像(out_size)中，1个物理单位对应多少像素。
    """
    H = W = out_size
    hi = out_size * oversample
    pad = int(hi * pad_ratio)

    # 收集所有点，计算 bbox
    all_pts = [p for loop in loops for p in loop]
    if len(all_pts) == 0:
        return torch.zeros((1, H, W), dtype=torch.float32), 1.0

    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    min_x, max_x = float(min(xs)), float(max(xs))
    min_y, max_y = float(min(ys)), float(max(ys))

    width = max(max_x - min_x, 1e-6)
    height = max(max_y - min_y, 1e-6)

    # 等比缩放到 hi x hi（留 pad，且居中）
    # scale_hi 是在高分辨率画布下的缩放比（像素/物理单位）
    scale_hi = (hi - 2 * pad) / max(width, height)
    dx = pad + (hi - 2 * pad - width * scale_hi) * 0.5
    dy = pad + (hi - 2 * pad - height * scale_hi) * 0.5

    def transform(p: Tuple[float, float]) -> Tuple[float, float]:
        x, y = p
        # 注意：图像坐标 y 轴向下，因此这里用 max_y - y 做翻转
        xx = (x - min_x) * scale_hi + dx
        yy = (max_y - y) * scale_hi + dy
        return (float(xx), float(yy))

    img_hi = Image.new("L", (hi, hi), 0)
    draw = ImageDraw.Draw(img_hi)

    line_w = max(1, oversample)  # 高分辨率下线宽稍加粗一点
    for loop in loops:
        pts = [transform(p) for p in loop]
        if len(pts) < 2:
            continue
        # 闭合轮廓：最后连回第一个点
        draw.line(pts + [pts[0]], fill=255, width=line_w)

    # 下采样到目标大小：得到更平滑的灰度边缘
    img = img_hi.resize((W, H), resample=Image.LANCZOS)   #type: ignore
    arr = np.array(img, dtype=np.float32) / 255.0

    # 计算最终输出图层面的 scale (像素/物理单位)
    final_scale = scale_hi / oversample

    return torch.from_numpy(arr).unsqueeze(0), final_scale  # [1,H,W], float

def rasterize_loops_to_filled_mask(
    loops: List[List[Tuple[float, float]]],
    out_size: int = 128,
    oversample: int = 4,
    pad_ratio: float = 0.05,
) -> Tuple[torch.Tensor, float]:
    """
    将多个轮廓环 rasterize 成一张二值掩码图（轮廓内部填充为白，背景黑）。
    采用 oversample + downsample 方式产生抗锯齿边缘。
    返回：(Tensor [1, H, W], scale_factor)
    """
    H = W = out_size
    hi = out_size * oversample
    pad = int(hi * pad_ratio)

    # 收集所有点，计算 bbox
    all_pts = [p for loop in loops for p in loop]
    if len(all_pts) == 0:
        return torch.zeros((1, H, W), dtype=torch.float32), 1.0

    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    min_x, max_x = float(min(xs)), float(max(xs))
    min_y, max_y = float(min(ys)), float(max(ys))

    width = max(max_x - min_x, 1e-6)
    height = max(max_y - min_y, 1e-6)

    # 等比缩放到 hi x hi（留 pad，且居中）
    scale_hi = (hi - 2 * pad) / max(width, height)
    dx = pad + (hi - 2 * pad - width * scale_hi) * 0.5
    dy = pad + (hi - 2 * pad - height * scale_hi) * 0.5

    def transform(p: Tuple[float, float]) -> Tuple[float, float]:
        x, y = p
        # 注意：图像坐标 y 轴向下，因此这里用 max_y - y 做翻转
        xx = (x - min_x) * scale_hi + dx
        yy = (max_y - y) * scale_hi + dy
        return (float(xx), float(yy))

    img_hi = Image.new("L", (hi, hi), 0)
    draw = ImageDraw.Draw(img_hi)

    for loop in loops:
        pts = [transform(p) for p in loop]
        # 多边形至少需要3个点
        if len(pts) < 3:
            continue
        
        # 使用 polygon 进行填充
        # fill=255 填充内部, outline=255 确保边缘也被覆盖
        draw.polygon(pts, fill=255, outline=255)

    # 下采样到目标大小：得到更平滑的灰度边缘
    img = img_hi.resize((W, H), resample=Image.LANCZOS)   #type: ignore
    arr = np.array(img, dtype=np.float32) / 255.0

    # 计算最终输出图层面的 scale (像素/物理单位)
    #如果要计算原始物理大小，可以用 final_size = out_size / final_scale
    final_scale = scale_hi / oversample 

    return torch.from_numpy(arr).unsqueeze(0), final_scale  # [1,H,W], float

##以下部分为新添加的特征计算函数

def _bfs_all_pairs_shortest_paths(adj: List[List[int]]) -> np.ndarray:
    """
    无权图 all-pairs shortest paths，BFS 版本。
    返回 dist: (N,N) float32，未连通为 +inf
    """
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


def compute_struct_and_type_distance_features(
    A_bin: np.ndarray,
    y: torch.Tensor,
    self_loop_count: np.ndarray,
    num_types: int,
    hop_k: int = 3,
    sigma: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """
    输入：
      A_bin: (N,N) 二值邻接矩阵（建议已去自环）
      y: (N,) long 节点类型
      self_loop_count: (N,) 每节点自环条数（可以为0）
      num_types: 当前label2id大小（后续会统一pad到全局最终大小）
    输出（节点级特征）：
      deg_norm: (N,1)
      self_loop: (N,1)
      hop_sizes: (N,hop_k)
      nei_hist_norm: (N,num_types)
      dist_rbf: (N,num_types)
      type_present_mask: (num_types,) 0/1
      type_counts: (num_types,)
    """
    n = A_bin.shape[0]
    if n == 0:
        # 全空图
        return {
            "deg_norm": torch.zeros((0, 1), dtype=torch.float32),
            "self_loop": torch.zeros((0, 1), dtype=torch.float32),
            "hop_sizes": torch.zeros((0, hop_k), dtype=torch.float32),
            "nei_hist_norm": torch.zeros((0, num_types), dtype=torch.float32),
            "dist_rbf": torch.zeros((0, num_types), dtype=torch.float32),
            "type_present_mask": torch.zeros((num_types,), dtype=torch.float32),
            "type_counts": torch.zeros((num_types,), dtype=torch.float32),
        }

    y_np = y.detach().cpu().numpy().astype(np.int64)

    # ---------- adjacency list ----------
    adj = [list(np.where(A_bin[i] > 0)[0]) for i in range(n)]

    # ---------- degree (ignore self-loops because A_bin should already have diag=0) ----------
    deg = A_bin.sum(axis=1).astype(np.float32)  # (N,)
    deg_norm = deg / (deg.max() + 1e-6)

    # ---------- self-loop feature ----------
    self_loop = self_loop_count.astype(np.float32)
    self_loop_norm = self_loop / (self_loop.max() + 1e-6)

    # ---------- 1-hop neighbor label histogram ----------
    nei_hist = np.zeros((n, num_types), dtype=np.float32)
    for i in range(n):
        for j in adj[i]:
            t = y_np[j]
            if 0 <= t < num_types:
                nei_hist[i, t] += 1.0
    # normalize by degree (avoid div0)
    nei_hist_norm = nei_hist / (deg[:, None] + 1e-6)

    # ---------- all-pairs shortest paths ----------
    dist = _bfs_all_pairs_shortest_paths(adj)  # (N,N) inf for disconnected

    finite = dist[np.isfinite(dist)]
    diameter = float(finite.max()) if finite.size > 0 else 1.0
    diameter = max(diameter, 1.0)

    # ---------- hop sizes ----------
    hop_sizes = np.zeros((n, hop_k), dtype=np.float32)
    for r in range(1, hop_k + 1):
        hop_sizes[:, r - 1] = (dist == float(r)).sum(axis=1).astype(np.float32)

    # ---------- type present mask & counts ----------
    type_counts = np.zeros((num_types,), dtype=np.float32)
    for t in y_np:
        if 0 <= t < num_types:
            type_counts[t] += 1.0
    type_present_mask = (type_counts > 0).astype(np.float32)

    # ---------- min dist to each type-set ----------
    # if type missing -> use (diameter + 1)
    fill_d = diameter + 1.0
    min_dist = np.full((n, num_types), fill_d, dtype=np.float32)
    for t in range(num_types):
        idx = np.where(y_np == t)[0]
        if idx.size == 0:
            continue
        # min over nodes of that type
        dmin = np.min(dist[:, idx], axis=1)
        dmin[~np.isfinite(dmin)] = fill_d
        min_dist[:, t] = dmin.astype(np.float32)

    # RBF transform (make near/far differences smoother)
    dist_rbf = np.exp(-min_dist / max(sigma, 1e-6)).astype(np.float32)

    return {
        "deg_norm": torch.from_numpy(deg_norm).unsqueeze(1),                 # (N,1)
        "self_loop": torch.from_numpy(self_loop_norm).unsqueeze(1),          # (N,1)
        "hop_sizes": torch.from_numpy(hop_sizes),                            # (N,hop_k)
        "nei_hist_norm": torch.from_numpy(nei_hist_norm),                    # (N,num_types)
        "dist_rbf": torch.from_numpy(dist_rbf),                              # (N,num_types)
        "type_present_mask": torch.from_numpy(type_present_mask),            # (num_types,)
        "type_counts": torch.from_numpy(type_counts),                        # (num_types,)
    }


def pad_type_dependent_features_inplace(
    data: Data,
    final_num_types: int,
) -> None:
    """
    由于 label2id 是遍历时动态增长的，某些图的 num_types 较小。
    这里把所有 type-dependent 特征 padding 到 final_num_types，保证训练时维度一致。
    """
    n = data.num_nodes

    def _pad_node_mat(name: str):
        if not hasattr(data, name):
            return
        mat: torch.Tensor = getattr(data, name)
        if mat.size(1) == final_num_types:
            return
        if mat.size(1) > final_num_types:
            setattr(data, name, mat[:, :final_num_types])
            return
        pad = torch.zeros((n, final_num_types - mat.size(1)), dtype=mat.dtype)
        setattr(data, name, torch.cat([mat, pad], dim=1))

    def _pad_vec(name: str):
        if not hasattr(data, name):
            return
        v: torch.Tensor = getattr(data, name)
        if v.numel() == final_num_types:
            return
        if v.numel() > final_num_types:
            setattr(data, name, v[:final_num_types])
            return
        pad = torch.zeros((final_num_types - v.numel(),), dtype=v.dtype)
        setattr(data, name, torch.cat([v, pad], dim=0))

    _pad_node_mat("nei_hist_norm")
    _pad_node_mat("dist_rbf")
    _pad_vec("type_present_mask")
    _pad_vec("type_counts")

    # 重新构造 cond_struct（如果已存在）
    if hasattr(data, "cond_struct"):
        # 重新按同样规则拼一次
        deg_norm = data.deg_norm
        self_loop = data.self_loop
        hop_sizes = data.hop_sizes
        nei_hist_norm = data.nei_hist_norm
        dist_rbf = data.dist_rbf
        type_mask = data.type_present_mask.unsqueeze(0).expand(n, -1)
        type_counts = data.type_counts.unsqueeze(0).expand(n, -1)

        data.cond_struct = torch.cat(
            [deg_norm, self_loop, hop_sizes, nei_hist_norm, dist_rbf, type_mask, type_counts],
            dim=1
        )
# =========================
# 3) 构图：panels/stitches -> PyG Data
# =========================

def compute_lpe_from_adjacency(A: np.ndarray, k: int = 8, eps: float = 1e-8) -> torch.Tensor:
    """
    计算拉普拉斯位置嵌入（LPE）。
    这里用“对称归一化拉普拉斯” 底层逻辑与pyg相同，但是更适用于简单图结构
        L = I - D^{-1/2} A D^{-1/2}
    取其特征向量（跳过接近 0 的特征值），取前 k 维，不足则补 0。

    返回：Tensor [num_nodes, k]
    """
    n = A.shape[0]
    if n == 0:
        return torch.zeros((0, k), dtype=torch.float32)

    # 度
    d = A.sum(axis=1)
    inv_sqrt = np.zeros_like(d, dtype=np.float32)
    mask = d > eps
    inv_sqrt[mask] = 1.0 / np.sqrt(d[mask])

    D_inv_sqrt = np.diag(inv_sqrt)
    I = np.eye(n, dtype=np.float32)
    L = I - D_inv_sqrt @ A @ D_inv_sqrt

    # 特征分解（小图用 dense eigh 很合适；版片数量通常不会很大）
    evals, evecs = np.linalg.eigh(L)  # evals 升序

    # 找到“非零”特征值对应的向量（过滤掉连通分量导致的多个 0 特征值）
    valid = np.where(evals > eps)[0]
    if len(valid) == 0:
        return torch.zeros((n, k), dtype=torch.float32)

    take = valid[:k]
    pe = evecs[:, take]  # [n, <=k]

    # 符号对齐：每列找绝对值最大的位置，令其为正（避免随机翻符号）
    for j in range(pe.shape[1]):
        col = pe[:, j]
        idx = np.argmax(np.abs(col))
        if col[idx] < 0:
            pe[:, j] = -col

    # 补齐到 k 维
    if pe.shape[1] < k:
        pad = np.zeros((n, k - pe.shape[1]), dtype=np.float32)
        pe = np.concatenate([pe.astype(np.float32), pad], axis=1)
    else:
        pe = pe.astype(np.float32)

    return torch.from_numpy(pe)  # [n,k]

def build_graph_from_json(
    json_path: str,
    label2id: Dict[str, int],
    image_size: int = 128,
    samples_per_edge: int = 32,
    lpe_dim: int = 8,
    oversample: int = 4,

    hop_k: int = 3,
    sigma: float = 1.0,
) -> Data:
    """
    读取单个 garment JSON，构建 PyG Data：
      - x: [N,1,H,W] 轮廓灰度图
      - y: [N] label id
      - edge_index: [2,E] 缝纫关系
      - LPE: [N, lpe_dim] 拉普拉斯位置嵌入
    """
    with open(json_path, "r", encoding="utf-8") as f:
        obj = json.load(f)

    panels = obj.get("panels", [])
    stitches = obj.get("stitches", [])

    # 版片 id -> node index
    pieceid_to_idx = {p["id"]: i for i, p in enumerate(panels)}
    num_nodes = len(panels)

    # -------- nodes: x, y --------
    node_imgs: List[torch.Tensor] = []
    node_y: List[int] = []
    node_label_str: List[str] = []
    node_panel_id: List[str] = []
    node_scales: List[float] = [] # 存储缩放比例
    for p in panels:
        lbl = p.get("label", "UNKNOWN")
        if lbl not in label2id:
            label2id[lbl] = len(label2id)
        y_id = label2id[lbl]

        loops = extract_panel_loops(p, samples_per_edge=samples_per_edge)
        # img, scale = rasterize_loops_to_grayscale(
        #     loops=loops,
        #     out_size=image_size,
        #     oversample=oversample,
        # )  # [1,H,W], scale
        img, scale = rasterize_loops_to_filled_mask(
            loops=loops,
            out_size=image_size,
            oversample=oversample)   # [1,H,W], scale

        node_imgs.append(img)
        node_y.append(y_id)
        node_label_str.append(lbl)
        node_panel_id.append(p.get("id", ""))
        node_scales.append(scale)
        
    if num_nodes > 0:
        x = torch.stack(node_imgs, dim=0).to(torch.float32)  # [N,1,H,W]
        y = torch.tensor(node_y, dtype=torch.long)           # [N]
        scales = torch.tensor(node_scales, dtype=torch.float32).unsqueeze(1) # [N, 1]
    else:
        x = torch.zeros((0, 1, image_size, image_size), dtype=torch.float32)
        y = torch.zeros((0,), dtype=torch.long)
        scales = torch.zeros((0, 1), dtype=torch.float32)

    # -------- edges: edge_index --------
    # 这里把每条 stitch 当作一条“无向关系”，在 edge_index 里存成双向两条边
    edge_list: List[Tuple[int, int]] = []

    # 邻接矩阵（用于 LPE），忽略自环
    A = np.zeros((num_nodes, num_nodes), dtype=np.float32)

    # 记录每个节点自环次数（来自 stitches 中 u==v 的情况）
    self_loop_count = np.zeros((num_nodes,), dtype=np.int64)

    for st in stitches:
        if not (isinstance(st, list) and len(st) == 2):
            continue
        seg_a, seg_b = st[0], st[1]
        a_piece = seg_a.get("start", {}).get("clothPieceId", None)
        b_piece = seg_b.get("start", {}).get("clothPieceId", None)
        if a_piece is None or b_piece is None:
            continue
        if a_piece not in pieceid_to_idx or b_piece not in pieceid_to_idx:
            continue

        u = pieceid_to_idx[a_piece]
        v = pieceid_to_idx[b_piece]

        if u == v:
            # 自环：只保留一条 (u,u)（避免你之前双向导致重复两条）
            edge_list.append((u, u))
            self_loop_count[u] += 1
            # LPE 邻接矩阵仍然忽略自环
            continue

        # 普通边：双向
        edge_list.append((u, v))
        edge_list.append((v, u))

        A[u, v] += 1.0
        A[v, u] += 1.0

    if len(edge_list) > 0:
        edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
    # -------- LPE --------
    LPE = compute_lpe_from_adjacency(A, k=lpe_dim)  # [N,k]


 # ===== 新增：结构特征 + 到每类标签集合的最短距离 =====
    # 用去自环的二值邻接做 BFS/局部结构（更合理、更稳定）
    A_bin = (A > 0).astype(np.float32)  # (N,N), diag already 0 due to ignoring self-loops above
    num_types_now = len(label2id)

    feats = compute_struct_and_type_distance_features(
        A_bin=A_bin,
        y=y,
        self_loop_count=self_loop_count,
        num_types=num_types_now,
        hop_k=hop_k,
        sigma=sigma,
    )
    

    # -------- Data --------
    data = Data(x=x, edge_index=edge_index, y=y)
    data.LPE = LPE  # [N, lpe_dim] 拉普拉斯位置嵌入
    data.scales = scales  # (N,1) 存储缩放比例 (pixels per physical unit)
     # 保存组件（便于后续 pad）                                        # 总计 N*（1+1+hop_k+4*num_types_now） 目前暂定为61
    data.deg_norm = feats["deg_norm"].to(torch.float32)               # (N,1) 节点的“去自环度”的归一化值。
    data.self_loop = feats["self_loop"].to(torch.float32)             # (N,1) 节点在 stitches 里出现自环（u==v）的次数，做了归一化
    data.hop_sizes = feats["hop_sizes"].to(torch.float32)             # (N,hop_k) 1-hop / 2-hop / 3-hop 邻域里有多少节点（数量统计）
    data.nei_hist_norm = feats["nei_hist_norm"].to(torch.float32)     # (N,num_types_now) 节点 1-hop 邻居的标签类型分布（归一化直方图）
    data.dist_rbf = feats["dist_rbf"].to(torch.float32)               # (N,num_types_now) 到每个标签类型集合的最短路距离（min-dist-to-type），再做 RBF 平滑。
    data.type_present_mask = feats["type_present_mask"].to(torch.float32)  # (num_types_now,) ：这件衣服图里是否出现每种类型（整图级信息，复制到每个节点）
    data.type_counts = feats["type_counts"].to(torch.float32)              # (num_types_now,) 这件衣服里每种类型的数量（整图级信息，也复制到每个节点 ) typenew暂时都是14不会扩容

    # 直接拼出一个节点条件向量（注意：后续 build_dataset 会 pad 再重拼一次）
    n = data.num_nodes
    type_mask = data.type_present_mask.unsqueeze(0).expand(n, -1)
    type_counts = data.type_counts.unsqueeze(0).expand(n, -1)
    data.cond_struct = torch.cat(
        [data.deg_norm, data.self_loop, data.hop_sizes, data.nei_hist_norm, data.dist_rbf, type_mask, type_counts],
        dim=1
    )  # (N, struct_dim_now)
    # ==================
    # 保留一些调试用信息
    data.panel_label_str = node_label_str  # list[str]
    data.panel_ids = node_panel_id         # list[str]
    data.file_name = os.path.basename(json_path)

    return data


# =========================
# 4) 遍历文件夹 -> 批量生成图 -> 保存
# =========================

def iter_json_files(root_dir: str) -> List[str]:
    """递归遍历 root_dir 下所有 .json 文件。"""
    paths = []
    for dp, _, fnames in os.walk(root_dir):
        for fn in fnames:
            if fn.lower().endswith(".json"):
                paths.append(os.path.join(dp, fn))
    paths.sort()
    return paths


def build_dataset_from_folder(
    json_dir: str,
    out_pt_path: str,
    image_size: int = 128,
    samples_per_edge: int = 32,
    lpe_dim: int = 8,
    oversample: int = 4,
) -> None:
    """
    遍历文件夹，将每个 json 转成一个 PyG Data，最后存成一个 .pt 文件：
      torch.save({
        "graphs": List[Data],
        "meta": {
            "label2id": {...},
            "id2label": [...],
            "image_size": ...,
            "samples_per_edge": ...,
            "lpe_dim": ...
        }
      }, out_pt_path)
    """
    json_paths = iter_json_files(json_dir)
    if len(json_paths) == 0:
        raise FileNotFoundError(f"未在目录中找到任何 json: {json_dir}")

    label2id: Dict[str, int] = {'腰后': 0, '腰前': 1, '裙前中': 2, '衣身前中': 3, '领': 4, '衣身后中': 5, '右袖': 6, '裙后中': 7, '左袖': 8, '右前裤': 9, '右后裤': 10, '左后裤': 11, '左前裤': 12, '腰': 13}
    graphs: List[Data] = []

    for p in json_paths:
        try:
            g = build_graph_from_json(
                json_path=p,
                label2id=label2id,
                image_size=image_size,
                samples_per_edge=samples_per_edge,
                lpe_dim=lpe_dim,
                oversample=oversample,
            )
            graphs.append(g)
        except Exception as e:
            # 你也可以选择直接 raise；这里选择跳过坏文件并打印
            print(f"[WARN] 处理失败，跳过: {p}\n  -> {repr(e)}")

    id2label = [None] * len(label2id)
    for k, v in label2id.items():
        id2label[v] = k    # type: ignore

    final_num_types = len(label2id)
    for g in graphs:
        pad_type_dependent_features_inplace(g, final_num_types)

    meta = {
        "label2id": label2id,
        "id2label": id2label,
        "image_size": image_size,
        "samples_per_edge": samples_per_edge,
        "lpe_dim": lpe_dim,
        "oversample": oversample,
        "num_graphs": len(graphs),
        "num_types": final_num_types,
        "hop_k": 3,         # 你也可以把 hop_k/sigma 传入并存进 meta
        "sigma": 1.0,
    }

    os.makedirs(os.path.dirname(out_pt_path) or ".", exist_ok=True)
    torch.save({"graphs": graphs, "meta": meta}, out_pt_path)
    print(f"[OK] 保存完成: {out_pt_path}")
    print(f"     图数量: {len(graphs)}")
    print(f"     label 类别数: {len(label2id)}")


if __name__ == "__main__":
    # 例子：
    #   python build_dataset.py 这里直接写死路径更清晰
    json_dir = r"E:\jsondatas_test"
    out_path = "datas/garment_graph_dataset__scalesize_512_test.pt"

    build_dataset_from_folder(
        json_dir=json_dir,
        out_pt_path=out_path,
        image_size=512,        # 轮廓灰度图大小
        samples_per_edge=64,   # 每条边采样点数（越大轮廓越细，但更慢）
        lpe_dim=8,             # LPE 维度
        oversample=2,          # 抗锯齿倍率
    )

    # 加载：
    # obj = torch.load(out_path)
    # graphs = obj["graphs"]        # List[Data]
    # meta = obj["meta"]            # label2id 等信息
