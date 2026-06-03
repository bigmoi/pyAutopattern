import torch
import cv2
import os
import json
import numpy as np

# --- Hack for torch.load ---
_real_torch_load = torch.load
def trusted_torch_load(*args, **kwargs):
    kwargs["weights_only"] = False
    return _real_torch_load(*args, **kwargs)
torch.load = trusted_torch_load
# ---------------------------

data_path = "datas/garment_graph_dataset__scalesize_512.pt"
output_img_dir = "./data/train/images"
output_json_path = "./data/train/metadata.json"

os.makedirs(output_img_dir, exist_ok=True)

print(f"正在加载 {data_path} (可能较慢)...")
full_data_obj = torch.load(data_path, map_location='cpu')

# 1. 识别数据结构 (Dict 还是 List)
if isinstance(full_data_obj, dict) and "graphs" in full_data_obj:
    graphs = full_data_obj["graphs"]
    print("检测到字典格式，提取 'graphs' 内容...")
else:
    graphs = full_data_obj
    print("检测到列表格式...")

print(f"共加载 {len(graphs)} 个图数据")

metadata_list = []
global_idx = 0

print("开始拆解...")

for g_idx, data in enumerate(graphs):
    # PyG Data 对象通常包含节点特征 x
    # 假设 data.x 是 [Num_Nodes, Channels, H, W] 或类似形式
    # 或者是 [Num_Nodes, H, W]
    if not hasattr(data, "x"):
        print(f"跳过图 {g_idx}: 没有 x 属性")
        continue

    # 获取节点数量
    num_nodes = data.x.shape[0]

    # --- 预处理：构建邻接表以便存储图结构 ---
    node_adj = [[] for _ in range(num_nodes)]
    if hasattr(data, "edge_index") and data.edge_index is not None:
        # edge_index shape: [2, E]
        src, dst = data.edge_index
        for u, v in zip(src.tolist(), dst.tolist()):
            if 0 <= u < num_nodes:
                node_adj[u].append(v)
    # -------------------------------------
    
    for n_idx in range(num_nodes):
        # --- A. 提取并保存图片 ---
        img_tensor = data.x[n_idx] # shape: [1, H, W] or [H, W]
        
        # Tensor -> Numpy
        img_np = img_tensor.detach().numpy()
        
        # 维度处理: 去掉 Channel 维 (如果是 1)
        if img_np.ndim == 3 and img_np.shape[0] == 1:
            img_np = img_np[0] # [1, H, W] -> [H, W]
        elif img_np.ndim == 3 and img_np.shape[-1] == 1:
            img_np = img_np[:, :, 0] # [H, W, 1] -> [H, W]
            
        # 归一化检测与恢复 (0~1 或 -1~1 -> 0~255)
        min_v, max_v = img_np.min(), img_np.max()
        
        # 这里的逻辑根据你的数据预处理来定，通常情况：
        if min_v < -0.1: 
            # 假设是 [-1, 1] -> [0, 255]
            img_np = ((img_np + 1) / 2.0) * 255.0
        elif max_v <= 1.1: 
            # 假设是 [0, 1] -> [0, 255]
            img_np = img_np * 255.0
        # else: 假设已经是 0-255，不做处理
            
        img_np = np.clip(img_np, 0, 255).astype(np.uint8)
        
        img_name = f"{global_idx:06d}.png"
        save_path = os.path.join(output_img_dir, img_name)
        
        # 保存图片
        cv2.imwrite(save_path, img_np)
        
        # --- B. 提取元数据 ---
        meta_item = {
            "img_path": save_path,
            "imagename": img_name, # HuggingFace dataset 常用字段
            "labelid": int(data.y[n_idx].item()) if hasattr(data, "y") else 0,
            "LPE": data.LPE[n_idx].tolist() if hasattr(data, "LPE") else [],
            "cond_struct": data.cond_struct[n_idx].tolist() if hasattr(data, "cond_struct") else [],
            # 调试信息
            "graph_idx": g_idx,
            "node_idx": n_idx,
            "graph_num_node":num_nodes,
            "neighbors": node_adj[n_idx]  # 保存该节点连接到的其他节点索引
        }
        
        # 尝试提取 scales / sizes
        # 注意：检查 scale 是属于图级别还是节点级别
        
        if hasattr(data, "scales"):
            if isinstance(data.scales, torch.Tensor) and data.scales.shape[0] == num_nodes: # 如果正好也是N个
                 meta_item["scales"] = data.scales[n_idx].tolist()
            elif hasattr(data.scales, "tolist"):
                 meta_item["scales"] = data.scales.tolist()
            else:
                 meta_item["scales"] = data.scales
        
        metadata_list.append(meta_item)
        global_idx += 1
        
    if (g_idx + 1) % 100 == 0:
        print(f"已处理 {g_idx + 1}/{len(graphs)} 个图...")

# 3. 保存 metadata.json
print(f"正在写入 Metadata 到 {output_json_path} ...")
with open(output_json_path, 'w') as f:
    json.dump(metadata_list, f, indent=None) 

print("拆解完成！")
