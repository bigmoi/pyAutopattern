import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
import os
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
import json
import shutil
# 导入两个模型的类
from .diffusion import DiffusionModel
from .latendiffusion import LatentDiffusion
from .scale_predmodel import IntegratedScaleRegressor
from utils.utils import PatternInjector
class CombineModel(pl.LightningModule):
    def __init__(self, diffu_ckpt_path, scale_ckpt_path, json_folder=None):
        super().__init__()
        self.json_folder = json_folder
        # 1. 加载 Diffusion 模型 (负责图像生成)
        print(f"Loading Diffusion Model from {diffu_ckpt_path}...")
        try:
            self.diffusion_model = DiffusionModel.load_from_checkpoint(diffu_ckpt_path)
        except :
            self.diffusion_model = LatentDiffusion.load_from_checkpoint(diffu_ckpt_path)
        self.diffusion_model.eval()
        self.diffusion_model.freeze() # 冻结参数，只做推理
        
        # 2. 加载 Scale 模型 (负责尺寸预测)
        print(f"Loading Scale Model from {scale_ckpt_path}...")
        self.scale_model = IntegratedScaleRegressor.load_from_checkpoint(scale_ckpt_path)
        self.scale_model.eval()
        self.scale_model.freeze()

        # 保存配置以便查看
        self.diffu_config = self.diffusion_model.model_config
        self.scale_config = self.scale_model.model_config

    def forward(self, labelid, LPE, cond_struct, seed=None):
        # 即使是推理，也建议在 forward 里写主逻辑
        # batch 是 PyG DataBatch 对象
        
        # --- A. 预测 Scale ---
        # ScaleModel 需要: labelid, LPE, cond_struct
        y_log_scale = self.scale_model(
            labelids=labelid,
            LPE=LPE,
            cond_struct=cond_struct
        ).squeeze()
        
        # 还原回物理尺寸
        pred_scales = torch.exp(y_log_scale)
        
        # --- B. 预测 Image ---
        rng_state = None
        cuda_rng_state = None
        if seed is not None:
            # 1. 保存当前状态
            rng_state = torch.get_rng_state()
            if torch.cuda.is_available():
                cuda_rng_state = torch.cuda.get_rng_state()
            
            # 2. 设置新的临时种子
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)

        try:
            gen_images = self.diffusion_model.sample(
                labels=labelid,
                lpe=LPE,
                cond_struct=cond_struct,
                num_inference_steps=10,
                guidance_scale=2.5
            )
        finally:
            # 3. 应用seed完成，恢复原始状态 (以免影响后续操作)
            if seed is not None:
                torch.set_rng_state(rng_state)
                if cuda_rng_state is not None:
                    torch.cuda.set_rng_state(cuda_rng_state)
        
        return {
            "pred_scales": pred_scales,
            "pred_images": gen_images
        }

    def test_step(self, batch, batch_idx):
        # 适配 WholeGraphDataset 返回的字典格式
        # 假设 DataLoader batch_size=1，或者 default_collate 堆叠了 batch 维度 [B, ...]
        # batch 包含: 'features', 'edges', 'cond', 'scales', 'graph_idx'
        
        # 获取 Batch Size
        B = batch['features'].shape[0]
        
        # 创建可视化目录
        save_dir = os.path.join(self.logger.save_dir, "combine_vis")
        os.makedirs(save_dir, exist_ok=True)

        for b in range(B):
            # 提取单张图的数据 (去掉 Batch 维度)
            # cond 里的其实也是堆叠的，需要取 [b]
            cond_labelid = batch['cond']['labelid'][b] # [N]
            cond_LPE = batch['cond']['LPE'][b]         # [N, k]
            cond_struct = batch['cond']['cond_struct'][b] # [N, k2]
            
            gt_images = batch['features'][b]    # [N, C, H, W]
            gt_scales = batch['scales'][b]      # [N]
            edge_index = batch['edges'][b]      # [2, E]
            print(f"{batch.get('filename', None)[b]}")

             # 使用 os.urandom 确保即使脚本使用了 seed_everything 也能产生变化的种子
             #使得生成结果多样化
            # random_seed = int.from_bytes(os.urandom(4), "big")
            random_seed = None  # 如果想要可复现结果，可以设为 None
            # 1. infer
            output = self(
                labelid=cond_labelid,
                LPE=cond_LPE,
                cond_struct=cond_struct,
                seed=random_seed
            )
            
            pred_scales = output["pred_scales"]
            pred_images = output["pred_images"]
            
            # 2. 可视化
            self.save_visualization_result(
                batch_idx=batch_idx,
                sample_idx=b,
                gt_imgs=gt_images, 
                gt_scales=gt_scales,
                pred_imgs=pred_images, 
                pred_scales=pred_scales,
                edge_index=edge_index,
                labels=cond_labelid,
                filename=batch.get('filename', None)[b]
            )
            
    def save_visualization_result(self, batch_idx, sample_idx, gt_imgs, gt_scales, pred_imgs, pred_scales, edge_index, labels,filename=None):
        # 创建可视化目录: logs/.../combine_vis/sample_{batch_idx}_{sample_idx}
        # 为了和 GnnOptModel_size 保持某种一致性 (batch_idx 在那里唯一)，这里我们可以用 batch_idx * B + sample_idx，
        # 或者直接 batch_idx (如果 batch_size=1)
        # 这里使用 sample_{batch_idx}_{sample_idx} 确保唯一
        sample_dir = os.path.join(self.logger.save_dir, "combine_vis", f"sample_{batch_idx}_{sample_idx}")
        os.makedirs(sample_dir, exist_ok=True)
        
        N = gt_imgs.size(0)
        
        # 准备数据 (转 numpy)
        gt_scales_np = gt_scales.detach().cpu().numpy()
        edge_index_np = edge_index.detach().cpu().numpy()
        preds_scales_np = pred_scales.detach().cpu().numpy()
        label_ids_np = labels.detach().cpu().numpy()

        src_json_path = None
        if self.json_folder and filename:
            base_name = os.path.splitext(filename)[0]
            target_json_name = f"{base_name}.json"
            
            # 搜索逻辑
            possible_path = os.path.join(self.json_folder, target_json_name)
            if os.path.exists(possible_path):
                src_json_path = possible_path
            else:
                for root, dirs, files in os.walk(self.json_folder):
                    if target_json_name in files:
                        src_json_path = os.path.join(root, target_json_name)
                        break
            
            # 如果找到了模板，先复制一份原始的作为备份
            if src_json_path:
                shutil.copy(src_json_path, os.path.join(sample_dir, "template.json"))
            else:
                print(f"Warning: Template JSON {target_json_name} not found.")
         # =========================================================
        # 【新增功能】: 缝纫线复用与新版片注入
        # =========================================================
        if src_json_path:
            print(f"Generating sewn garment JSON for {filename}...")
            # A. 构建 contour_map: { 'json_id': contour_points }
            contour_map = {}
            for i in range(N):
                # 1. 获取 ID
                # 版片下标 与 JSON 中的 panel id 是一一对应的 (string format)
                lbl_val = i
                if isinstance(lbl_val, np.ndarray): lbl_val = lbl_val.item()
                json_id = str(int(lbl_val)) 
                # 2. 获取预测的图像 Tensor
                # pred_imgs shape [N, C, H, W] -> 取第 i 个 [C, H, W]
                img_tensor = pred_imgs[i] 
                # 3. 使用 Utils 提取轮廓
                # scale_factor: 使用 GT scale 进行物理尺寸缩放
                current_scale = float(gt_scales_np[i].item())  # 使用 GT scale 作为参考
                # 如果想利用预测的物理尺寸(pred_scales)来缩放轮廓，可以取消下面注释：
                # current_scale = float(pred_scales[i].item()) / image_resolution_constant 
                
                contour = contour = PatternInjector.get_contour_from_tensor(
                    img_tensor, 
                    predicted_scale=current_scale  # 传入预测值
                )
                
                if contour is not None:
                    contour_map[json_id] = contour

            # B. 调用工具类生成结果
            output_json_path = os.path.join(sample_dir, "pred_garment.json")
            success, optimized_contours = PatternInjector.inject_shapes(
                template_json_path=src_json_path,
                contour_map=contour_map,
                output_path=output_json_path
            )
            
            if success:
                print(f"Successfully saved sewn JSON to {output_json_path}")
                #保存优化后的可视化图 (与模型命名一致)
                for i in range(N):
                     lbl = int(label_ids_np[i]) if not isinstance(label_ids_np[i], np.ndarray) else int(label_ids_np[i].item())
                     # 之前构建 contour_map 时使用了 str(int(lbl_val)) 其中 lbl_val=i
                     json_id = str(i) 
                     
                     if json_id in optimized_contours:
                         pts = optimized_contours[json_id]
                         # 命名规范: node_{i}_label_{lbl}_optimized.png
                        #  vis_path = os.path.join(sample_dir, f"node_{i}_label_{lbl}_optimized.png")
                         vis_path = os.path.join(sample_dir, f"node_{i}_label_{lbl}_pred.png")
                         PatternInjector._save_filled_contour_image(pts, vis_path, canvas_size=128, oversample=4)
            else:
                print("Failed to inject shapes into JSON.")

        # 1. 保存 graph.json
        # 字段为 'scale'
        # edge_index 是 [2, E]
        edge_list = edge_index_np.tolist()
        nodes_list = []
        
        for i in range(N):
            s_val = round(float(gt_scales_np[i]), 3)
            nodes_list.append({
                "id": i+1,
                "x": 400, # 默认值，模仿参考代码
                "y": 400, # 默认值
                "scale": s_val  # 替换 size 字段
            })
            
        json_path = os.path.join(sample_dir, "graph.json")
        with open(json_path, 'w') as f:
            f.write('{\n  "nodes": [\n')
            f.write(",\n".join(f"    {json.dumps(node)}" for node in nodes_list))
            f.write('\n  ],\n  "edges": [\n')
            f.write(",\n".join(f"    {json.dumps(edge)}" for edge in edge_list))
            f.write('\n  ]\n}')
            
        # 2. 保存 Overview (Graph Structure Visualization)
        self.visualize_graph_comparison(
            gt_imgs=gt_imgs, 
            gt_scales=gt_scales,
            pred_imgs=pred_imgs, 
            pred_scales=pred_scales,
            edge_index=edge_index,
            labels=labels,
            save_path=os.path.join(sample_dir, "overview.png")
        )
        
        # 3. 保存单独的节点图片
        # 假设图片范围 roughly [-1,1] or [0,1]
        gt_imgs_np = (gt_imgs.detach().cpu().numpy() / 2.0 + 0.5).clip(0, 1)
        pred_imgs_np = (pred_imgs.detach().cpu().numpy() / 2.0 + 0.5).clip(0, 1)
        if gt_imgs_np.shape[1] == 1:
            gt_imgs_np = gt_imgs_np.squeeze(1)
        if pred_imgs_np.shape[1] == 1:
            pred_imgs_np = pred_imgs_np.squeeze(1)
            
        for i in range(N):
            lbl = int(label_ids_np[i]) if not isinstance(label_ids_np[i], np.ndarray) else int(label_ids_np[i].item())
            
            # Save GT
            # node_{i}_label_{lbl}_gt.png
            plt.imsave(os.path.join(sample_dir, f"node_{i}_label_{lbl}_gt.png"), 
                       gt_imgs_np[i], cmap='gray')
            
            # Save Pred
            # node_{i}_label_{lbl}_pred.png
            # plt.imsave(os.path.join(sample_dir, f"node_{i}_label_{lbl}_pred.png"), 
            #            pred_imgs_np[i], cmap='gray')
                       
        print(f"Saved visualization for batch {batch_idx} sample {sample_idx} in {sample_dir}")

    def visualize_graph_comparison(self, gt_imgs, gt_scales, pred_imgs, pred_scales, edge_index, labels, save_path):
        """
        绘制两张图：左边是 GT 组装图，右边是 Predicted 组装图
        都在 Graph 拓扑结构上显示节点图片和 Scale 数值
        """
        N = gt_imgs.size(0)
        
        # 准备数据 (转 numpy)
        gt_imgs_np = (gt_imgs.detach().cpu().numpy() / 2.0 + 0.5).clip(0, 1) # [-1,1]->[0,1]
        if gt_imgs_np.shape[1] == 1: # [N, 1, H, W] -> [N, H, W]
            gt_imgs_np = gt_imgs_np.squeeze(1)
            
        pred_imgs_np = pred_imgs.detach().cpu().numpy()
        # 假设生成结果也是 [-1, 1] 范围
        pred_imgs_np = (pred_imgs_np / 2.0 + 0.5).clip(0, 1)

        if pred_imgs_np.shape[1] == 1:
            pred_imgs_np = pred_imgs_np.squeeze(1)

        gt_scales_np = gt_scales.detach().cpu().numpy()
        pred_scales_np = pred_scales.detach().cpu().numpy()
        labels_np = labels.detach().cpu().numpy()
        edges_np = edge_index.detach().cpu().numpy().T
        
        # 建图 (NetworkX) 用于算坐标
        # 注意: edge_index 可能包含自环或重复边，NetworkX 可以处理
        G = nx.Graph()
        G.add_nodes_from(range(N))
        G.add_edges_from(edges_np.tolist())
        
        # 布局：Kamada Kawai 只要图是连通的通常更美观
        # 如果不连通，NetworkX 会报错或者警告，spring_layout 更稳健
        try:
            if nx.is_connected(G):
                pos = nx.kamada_kawai_layout(G)
            else:
                pos = nx.spring_layout(G, seed=42, k=1/np.sqrt(N)*2.0, iterations=50)
        except:
             pos = nx.spring_layout(G, seed=42, k=1/np.sqrt(N)*2.0, iterations=50)
        
        # 绘图
        fig, axes = plt.subplots(1, 2, figsize=(20, 10))
        # 背景色
        fig.patch.set_facecolor('white')
        titles = ["Ground Truth", "Predicted Result"]
        data_pairs = [(gt_imgs_np, gt_scales_np), (pred_imgs_np, pred_scales_np)]
        
        for ax, title, (imgs, scales) in zip(axes, titles, data_pairs):
            ax.set_title(title, fontsize=20)
            ax.axis('off')
            
            # 画边
            for edge in edges_np:
                if edge[0] < N and edge[1] < N:
                    x_coords = [pos[edge[0]][0], pos[edge[1]][0]]
                    y_coords = [pos[edge[0]][1], pos[edge[1]][1]]
                    ax.plot(x_coords, y_coords, 'k-', alpha=0.3, linewidth=2, zorder=1)
            
            # 画节点
            for i in range(N):
                if i in pos:
                    x, y = pos[i]
                    img = imgs[i]
                    scale = scales[i]
                    if isinstance(scale, np.ndarray):
                        scale = scale.item()
                    label = labels_np[i]
                    if isinstance(label, np.ndarray):
                        label = label.item()
                    
                    # 图片
                    im = OffsetImage(img, zoom=1.0, cmap='gray')
                    ab = AnnotationBbox(im, (x, y), xycoords='data', frameon=True,
                                        bboxprops=dict(edgecolor='blue', linewidth=1))
                    ax.add_artist(ab)
                    
                    # 文字
                    text = f"L{label}\nS:{scale:.2f}"
                    ax.text(x, y-0.12, text, fontsize=10, ha='center', va='top', 
                            bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', boxstyle='round,pad=0.2'))

        plt.tight_layout()
        plt.savefig(save_path, dpi=100)
        plt.close()
