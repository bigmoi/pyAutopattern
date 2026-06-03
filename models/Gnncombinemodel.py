import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
import os
import shutil
import json
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from models.latenoptGnn import RefinedLatentDiffusion
from models.scale_predmodel import IntegratedScaleRegressor
from utils.utils import PatternInjector
import random
class GnnCombineModel(pl.LightningModule):
    def __init__(self, diffu_ckpt_path, scale_ckpt_path, json_folder=None):
        super().__init__()
        self.json_folder = json_folder
        
        # 1. 加载 GNN-Diffusion Refiner 模型
        # LatenoptGnn (RefinedLatentDiffusion)
        print(f"Loading RefinedLatentDiffusion from {diffu_ckpt_path}...")
        self.diffusion_model = RefinedLatentDiffusion.load_from_checkpoint(diffu_ckpt_path)
        self.diffusion_model.eval()
        self.diffusion_model.freeze()
        
        # 2. 加载 Scale 模型
        print(f"Loading Scale Model from {scale_ckpt_path}...")
        self.scale_model = IntegratedScaleRegressor.load_from_checkpoint(scale_ckpt_path)
        self.scale_model.eval()
        self.scale_model.freeze()

        # 保存配置
        self.diffu_config = self.diffusion_model.model_config
        self.scale_config = self.scale_model.model_config

    def external_graph_interface(self, graph_data):
        """
        外部接口占位符：接受Graph数据
        
        Args:
            graph_data: 预期包含节点特征、边、标签等信息的对象或字典
        
        TODO: 实现从外部格式到模型所需 PyG Data/Batch 格式的转换
        """
        print("External graph interface placeholder called.")
        pass

    def forward(self, batch, seed=None):
        """
        Args:
            batch: PyG Batch 对象, 包含 .labelid, .LPE, .cond_struct, .edge_index 等
            seed: 随机种子 (可选)
        """
        # --- A. 预测 Scale ---
        # ScaleModel 使用节点级特征
        y_log_scale = self.scale_model(
            labelids=batch.labelid,
            LPE=batch.LPE,
            cond_struct=batch.cond_struct
        ).squeeze()
        
        pred_scales = torch.exp(y_log_scale)
        
        # --- B. 预测 Image (使用 GNN Refiner) ---
        rng_state = None
        cuda_rng_state = None
        if seed is not None:
            rng_state = torch.get_rng_state()
            if torch.cuda.is_available():
                cuda_rng_state = torch.cuda.get_rng_state()
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)

        try:
            # 调用 RefinedLatentDiffusion 的 sample 方法
            # 该 sample 实现了 LDM 生成 + GNN 中途引导
            gen_images = self.diffusion_model.sample(
                labelid=batch.labelid,
                LPE=batch.LPE,
                cond_struct=batch,          # 传入整个 Batch 对象作为 cond_struct 容器
                num_inference_steps=50,     # 推理步数，可配置
                guidance_scale=2.5,         # CFG Scale
                gnn_guidance_scale=0.2      # GNN Refiner 引导强度
            )
        finally:
            if seed is not None:
                torch.set_rng_state(rng_state)
                if cuda_rng_state is not None:
                    torch.cuda.set_rng_state(cuda_rng_state)
        
        return {
            "pred_scales": pred_scales,
            "pred_images": gen_images
        }

    def test_step(self, batch, batch_idx):
        # batch 是 PyG Batch 对象，可能包含多个 Graph，最好使用单一 Batch 进行可视化
        
        # 1. Inference on whole batch
        random_seed = random.randint(0, 114514) 
        output = self(batch, seed=random_seed)
        
        pred_scales = output["pred_scales"]
        pred_images = output["pred_images"]
        
        # 2. De-batching and Visualization
        # 将 Batch 拆解回单个图进行保存
        ptr = batch.ptr
        num_graphs = batch.num_graphs
        
        # 可视化保存路径
        save_dir = os.path.join(self.logger.log_dir, "combine_vis")
        os.makedirs(save_dir, exist_ok=True)
        
        for idx in range(num_graphs):
            start = ptr[idx]
            end = ptr[idx+1]
            
            # Slice data for single graph
            p_scales = pred_scales[start:end]
            p_imgs = pred_images[start:end]
            
            gt_imgs = batch.image[start:end]
            gt_scl = batch.scales[start:end].squeeze()
            labels = batch.labelid[start:end]
            
            # Slice edges (Global indices -> Local indices)
            e_idx = batch.edge_index
            # 找到连接当前图内部节点的边
            mask = (e_idx[0] >= start) & (e_idx[0] < end)
            global_edges = e_idx[:, mask]
            local_edges = global_edges - start
            
            filename = batch.filename[idx]
            
            print(f"Processing Batch {batch_idx} Graph {idx}: {filename}")
            
            self.save_visualization_result(
                batch_idx=batch_idx,
                sample_idx=idx,
                gt_imgs=gt_imgs,
                gt_scales=gt_scl,
                pred_imgs=p_imgs,
                pred_scales=p_scales,
                edge_index=local_edges,
                labels=labels,
                filename=filename
            )

    def save_visualization_result(self, batch_idx, sample_idx, gt_imgs, gt_scales, pred_imgs, pred_scales, edge_index, labels, filename=None):
        # 目录结构: logs/.../combine_vis/sample_{batch_idx}_{sample_idx}
        sample_dir = os.path.join(self.logger.log_dir, "combine_vis", f"sample_{batch_idx}_{sample_idx}")
        os.makedirs(sample_dir, exist_ok=True)
        
        N = gt_imgs.size(0)
        
        # 转 numpy
        gt_scales_np = gt_scales.detach().cpu().numpy()
        edge_index_np = edge_index.detach().cpu().numpy()
        pred_scales_np = pred_scales.detach().cpu().numpy()
        label_ids_np = labels.detach().cpu().numpy()

        # ---------------------------------------------------------
        # A. JSON 注入与缝合 (如果提供了模板)
        # ---------------------------------------------------------
        src_json_path = None
        if self.json_folder and filename:
            base_name = os.path.splitext(filename)[0]
            target_json_name = f"{base_name}.json"
            
            # 搜索模板
            possible_path = os.path.join(self.json_folder, target_json_name)
            if os.path.exists(possible_path):
                src_json_path = possible_path
            else:
                for root, dirs, files in os.walk(self.json_folder):
                    if target_json_name in files:
                        src_json_path = os.path.join(root, target_json_name)
                        break
            
            if src_json_path:
                shutil.copy(src_json_path, os.path.join(sample_dir, "template.json"))
            else:
                print(f"Warning: Template JSON {target_json_name} not found.")

        if src_json_path:
            # 构建 contour_map
            contour_map = {}
            for i in range(N):
                # JSON id 通常是 string 格式的 label
                lbl_val = int(label_ids_np[i].item()) if isinstance(label_ids_np[i], np.ndarray) else int(label_ids_np[i])
                # 注意：这里假设 JSON 中的 panel ID 与我们在数据集中定义的 label 一致
                # 如果数据集的 i 并不是 ID，而是顺序索引，需要确认 PatternInjector 的约定。
                # 假设 PatternInjectorinject_shapes 使用 keys 匹配 template 里的 panel name/id
                # 在 Combinemodel 中使用的是 str(int(lbl_val)) ? 
                # 这里我们暂且用 str(i) 作为 key (对应 dataset 中的顺序), 具体视 template 而定
                # 原始代码里用的是 str(int(lbl_val))? No, original had `json_id = str(int(lbl_val))` where lbl_val came from loop index `i`.
                # Wait, original code: `lbl_val = i`, then `json_id = str(int(lbl_val))`. So it was index-based.
                
                json_id = str(i) # 使用索引作为 ID
                
                img_tensor = pred_imgs[i]
                # 使用 GT Scale 或 Pred Scale
                current_scale = float(gt_scales_np[i].item()) 
                
                contour = PatternInjector.get_contour_from_tensor(
                    img_tensor, 
                    predicted_scale=current_scale
                )
                if contour is not None:
                    contour_map[json_id] = contour

            output_json_path = os.path.join(sample_dir, "pred_garment.json")
            success, optimized_contours = PatternInjector.inject_shapes(
                template_json_path=src_json_path,
                contour_map=contour_map,
                output_path=output_json_path
            )
            
            if success:
                # 保存优化后的轮廓图
                for i in range(N):
                    lbl = int(label_ids_np[i].item())
                    json_id = str(i)
                    if json_id in optimized_contours:
                        pts = optimized_contours[json_id]
                        vis_path = os.path.join(sample_dir, f"node_{i}_label_{lbl}_pred.png")
                        PatternInjector._save_filled_contour_image(pts, vis_path, canvas_size=128, oversample=4)

        # ---------------------------------------------------------
        # B. 保存 graph.json (结构信息)
        # ---------------------------------------------------------
        edge_list = edge_index_np.tolist()
        nodes_list = []
        for i in range(N):
            s_val = round(float(gt_scales_np[i]), 3)
            nodes_list.append({
                "id": i+1, # 1-based index usually
                "x": 400,
                "y": 400,
                "scale": s_val
            })
            
        with open(os.path.join(sample_dir, "graph.json"), 'w') as f:
            json.dump({"nodes": nodes_list, "edges": edge_list}, f, indent=2)

        # ---------------------------------------------------------
        # C. 绘制 Overview 对比图
        # ---------------------------------------------------------
        self.visualize_graph_comparison(
            gt_imgs=gt_imgs, gt_scales=gt_scales,
            pred_imgs=pred_imgs, pred_scales=pred_scales,
            edge_index=edge_index, labels=labels,
            save_path=os.path.join(sample_dir, "overview.png")
        )

        # ---------------------------------------------------------
        # D. 保存单张 GT 图 (以便对比)
        # ---------------------------------------------------------
        gt_imgs_np = (gt_imgs.detach().cpu().numpy() / 2.0 + 0.5).clip(0, 1)
        if gt_imgs_np.shape[1] == 1: gt_imgs_np = gt_imgs_np.squeeze(1)
        
        for i in range(N):
            lbl = int(label_ids_np[i].item())
            plt.imsave(os.path.join(sample_dir, f"node_{i}_label_{lbl}_gt.png"), 
                       gt_imgs_np[i], cmap='gray')

    def visualize_graph_comparison(self, gt_imgs, gt_scales, pred_imgs, pred_scales, edge_index, labels, save_path):
        """绘制 GT 和 Pred 的图结构对比"""
        N = gt_imgs.size(0)
        
        # Prepare Data
        gt_imgs_np = (gt_imgs.detach().cpu().numpy() / 2.0 + 0.5).clip(0, 1)
        if gt_imgs_np.shape[1] == 1: gt_imgs_np = gt_imgs_np.squeeze(1)
        
        pred_imgs_np = pred_imgs.detach().cpu().numpy()
        pred_imgs_np = (pred_imgs_np / 2.0 + 0.5).clip(0, 1)
        if pred_imgs_np.shape[1] == 1: pred_imgs_np = pred_imgs_np.squeeze(1)
        
        gt_scales_np = gt_scales.detach().cpu().numpy()
        pred_scales_np = pred_scales.detach().cpu().numpy()
        labels_np = labels.detach().cpu().numpy()
        edges_np = edge_index.detach().cpu().numpy().T
        
        # Layout
        G = nx.Graph()
        G.add_nodes_from(range(N))
        G.add_edges_from(edges_np.tolist())
        
        try:
            if nx.is_connected(G):
                pos = nx.kamada_kawai_layout(G)
            else:
                pos = nx.spring_layout(G, seed=42, k=1/np.sqrt(N)*2.0)
        except:
             pos = nx.spring_layout(G, seed=42)

        # Plot
        fig, axes = plt.subplots(1, 2, figsize=(20, 10))
        fig.patch.set_facecolor('white')
        
        pairs = [("Ground Truth", gt_imgs_np, gt_scales_np), 
                 ("Predicted (GNN Guided)", pred_imgs_np, pred_scales_np)]
        
        for ax, (title, imgs, scales) in zip(axes, pairs):
            ax.set_title(title, fontsize=20)
            ax.axis('off')
            
            # Edges
            for edge in edges_np:
                if edge[0] < N and edge[1] < N:
                    x = [pos[edge[0]][0], pos[edge[1]][0]]
                    y = [pos[edge[0]][1], pos[edge[1]][1]]
                    ax.plot(x, y, 'k-', alpha=0.3, linewidth=2, zorder=1)
            
            # Nodes
            for i in range(N):
                if i in pos:
                    x, y = pos[i]
                    img = imgs[i]
                    scale = scales[i].item() if isinstance(scales[i], (torch.Tensor, np.ndarray)) else scales[i]
                    lbl = labels_np[i].item() if isinstance(labels_np[i], (torch.Tensor, np.ndarray)) else labels_np[i]
                    
                    im_box = OffsetImage(img, zoom=1.0, cmap='gray')
                    ab = AnnotationBbox(im_box, (x, y), xycoords='data', frameon=True,
                                        bboxprops=dict(edgecolor='blue', linewidth=1))
                    ax.add_artist(ab)
                    
                    # Info text
                    text = f"L{lbl}\nS:{scale:.2f}"
                    ax.text(x, y-0.12, text, fontsize=10, ha='center', va='top', 
                            bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', boxstyle='round,pad=0.2'))

        plt.tight_layout()
        plt.savefig(save_path, dpi=100)
        plt.close()
