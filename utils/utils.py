import importlib
import copy
from typing import Union, Iterable
import os

def instantiate_from_config(config, extra_args=None):
    # 根据配置字典实例化对象。
    if extra_args is not None:
        full_params = copy.deepcopy(config['params'])
        full_params.update(extra_args)
    else:
        full_params = config.get("params", dict())
    if not "target" in config:
        raise KeyError("Expected key `target` to instantiate.")
    return get_obj_from_str(config["target"])(**full_params)


def get_obj_from_str(string, reload=False):
    module, cls = string.rsplit(".", 1)
    if reload:
        module_imp = importlib.import_module(module)
        importlib.reload(module_imp)
    return getattr(importlib.import_module(module, package=None), cls)

import json
import cv2
import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter

class PatternInjector:
    @staticmethod
    def get_contour_from_tensor(img_tensor, predicted_scale, threshold=0.5):
        """
        优化版：从 Tensor 提取轮廓，专门针对 128x128 低分图进行抗锯齿优化。
        解决：边缘黑白中间带（振铃效应）和阶梯锯齿。
        """
        # 1. Tensor 转 Numpy
        img_np = img_tensor.detach().cpu().numpy()
        # 强制转换为 float32，防止 float16 (Half) 导致的 OpenCV不支持错误
        img_np = img_np.astype(np.float32)
        
        if img_np.ndim == 3:
            img_np = img_np.squeeze(0)
            
        # 归一化到 [0, 1] 浮点数 (保留浮点精度进行计算，不要过早转 uint8)
        if img_np.min() < 0:
            img_np = (img_np / 2.0 + 0.5)
        
        # -----------------------------------------------------------
        # 【优化步骤 1】: Padding (防止物体贴边导致轮廓不闭合)
        # -----------------------------------------------------------
        pad_size = 4
        # 使用 REFLECT 或 REPLICATE 填充，避免边缘突变
        img_padded = cv2.copyMakeBorder(img_np, pad_size, pad_size, pad_size, pad_size, cv2.BORDER_REFLECT_101)
        
        # -----------------------------------------------------------
        # 【优化步骤 2】: 高倍率 "软" 上采样
        # -----------------------------------------------------------
        # 原始 128 -> 4 倍可能不够，改为 8 倍以获得亚像素精度
        # 关键修改：使用 INTER_LINEAR 而非 INTER_CUBIC。
        # 原因：Cubic 会在边缘产生 "过冲" (也就是你看到的黑白中间带/光晕)，Linear 则保持单调渐变。
        upscale_factor = 4
        img_up = cv2.resize(img_padded, (0, 0), fx=upscale_factor, fy=upscale_factor, interpolation=cv2.INTER_LINEAR)
        
        # -----------------------------------------------------------
        # 【优化步骤 3】: 模拟 SDF (Signed Distance Field) 提取平滑边缘
        # -----------------------------------------------------------
        # 先转为 0-255
        img_8u = (np.clip(img_up, 0, 1) * 255).astype(np.uint8)
        
        # 形态学：闭运算 (Closing) -> 先膨胀后腐蚀
        # 作用：填补边缘细微的“毛刺”和内部微小孔洞，让边缘更扎实
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        img_morph = cv2.morphologyEx(img_8u, cv2.MORPH_CLOSE, kernel)
        
        # 高斯模糊：核要大一点，把"阶梯"彻底化开成"斜坡"
        # 配合高倍率上采样，这里的模糊实际上是在做平滑插值
        blur_size = 9 # 必须是奇数
        img_blur = cv2.GaussianBlur(img_morph, (blur_size, blur_size), 0)
        
        # -----------------------------------------------------------
        # 【优化步骤 4】: 提取轮廓
        # -----------------------------------------------------------
        # 严格二值化
        _, thresh = cv2.threshold(img_blur, int(threshold * 255), 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None
        
        # 取最大轮廓
        cnt = max(contours, key=cv2.contourArea)
        points = cnt.squeeze()
        
        if len(points.shape) < 2 or points.shape[0] < 3:
            return None
            
        points = points.astype(float)
        
        # -----------------------------------------------------------
        # 【优化步骤 5】: 坐标还原 (移除 Padding 和 Upscale 的影响)
        # -----------------------------------------------------------
        # 1. 除以上采样率
        points /= upscale_factor
        
        # 2. 减去 Padding 偏移
        points -= pad_size
        
        # -----------------------------------------------------------
        # 后续物理变换逻辑保持不变
        # -----------------------------------------------------------
        
        # Y轴翻转
        points[:, 1] = -points[:, 1]
        
        # 应用 Scale
        if predicted_scale > 1e-5:
            scale_factor = 1.0 / predicted_scale
            points *= scale_factor
        
        # 中心化
        centroid = np.mean(points, axis=0)
        points -= centroid

        return points

    @staticmethod
    def _resample_contour(points, num_samples=2000):
        """重采样为均匀点"""
        # 闭合
        points_closed = np.vstack((points, points[0]))
        
        # 累积距离
        dist = np.cumsum(np.sqrt(np.sum(np.diff(points_closed, axis=0)**2, axis=1)))
        dist = np.insert(dist, 0, 0)
        total_length = dist[-1]
        
        if total_length == 0:
            return points # 防止除零
            
        # 插值
        fx = interp1d(dist, points_closed[:, 0], kind='linear')
        fy = interp1d(dist, points_closed[:, 1], kind='linear')
        
        alpha = np.linspace(0, total_length, num_samples)
        # 生成新点 (去掉最后一个重复点)
        return np.column_stack((fx(alpha), fy(alpha)))[:-1]

    @staticmethod
    def _smooth_contour(points, window_length=51, polyorder=3, mode='wrap'):
        """
        使用 Savitzky-Golay 滤波器平滑轮廓
        :param points: [N, 2] 数组
        :param window_length: 窗口长度 (必须是奇数)
        :param polyorder: 多项式阶数
        :param mode: 'wrap'用于闭合轮廓, 'interp'用于非闭合片段
        """
        # SciPy savgol_filter 限制: 
        # 如果 mode 是 'interp', window_length 必须小于或等于 x 的长度
        # 即使我们在上面做了 len(points) < window_length 的判断
        # 但如果 len(points) 是偶数， adjusted window_length 变成 len-1 (比如 len=4, win=3)，这没问题
        # 但如果 len(points) 是 window_length 本身且是奇数，
        # 或者 len(points) 刚好比 window_length 小一丁点
        
        # 安全起见，强制校正 window_length
        num_points = len(points)
        if num_points < 3: # 太少无法平滑
            return points
            
        if window_length >= num_points:
            window_length = num_points
            if window_length % 2 == 0:
                window_length -= 1
        
        # 再次兜底检查
        if window_length < 3:
            return points
            
        # 分别平滑 X 和 Y
        try:
            x_smooth = savgol_filter(points[:, 0], window_length, polyorder, mode=mode)
            y_smooth = savgol_filter(points[:, 1], window_length, polyorder, mode=mode)
        except ValueError:
            # 万一报错（极少数边缘情况），原样返回
            return points
        
        return np.column_stack((x_smooth, y_smooth))

    @staticmethod
    def _resample_segment(points, num_samples):
        """对非闭合线段进行均匀重采样"""
        if len(points) < 2: return points
        
        dist = np.cumsum(np.sqrt(np.sum(np.diff(points, axis=0)**2, axis=1)))
        dist = np.insert(dist, 0, 0)
        total_length = dist[-1]
        
        if total_length == 0: return points
        
        # 即使只有2点，interp1d也能工作
        if len(points) == 2:
             # 直接线性插值
             t = np.linspace(0, 1, num_samples)
             return np.column_stack((
                 points[0,0] + (points[1,0]-points[0,0])*t,
                 points[0,1] + (points[1,1]-points[0,1])*t
             ))

        fx = interp1d(dist, points[:, 0], kind='linear')
        fy = interp1d(dist, points[:, 1], kind='linear')
        
        alpha = np.linspace(0, total_length, num_samples)
        return np.column_stack((fx(alpha), fy(alpha)))

    @staticmethod
    def _ensure_cw(points):
        """确保多边形是顺时针方向 (CW) """
        # 鞋带公式计算符号面积
        x = points[:, 0]
        y = points[:, 1]
        area = 0.5 * np.sum(x[:-1] * y[1:] - x[1:] * y[:-1] + x[-1] * y[0] - x[0] * y[-1])
        # 如果面积大于0，说明是逆时针(CCW)，需要反转为顺时针(CW)
        # 注意：这取决于坐标系定义，通常笛卡尔坐标系中 CCW 面积为正
        if area > 0: 
            return points[::-1]
        return points

    @staticmethod
    def _calculate_curvature_angles(points, k=10):
        """
        计算每个点的局部曲率角度 (0-180度)，用于检测角点。
        k: 步长，用于计算向量时不看相邻点，而是看前后第k个点，抗噪
        """
        num = len(points)
        angles = np.zeros(num)
        
        for i in range(num):
            p = points[i]
            p_prev = points[(i - k) % num]
            p_next = points[(i + k) % num]
            
            v1 = p - p_prev
            v2 = p_next - p
            
            # 计算向量夹角
            norm1 = np.linalg.norm(v1)
            norm2 = np.linalg.norm(v2)
            
            if norm1 < 1e-6 or norm2 < 1e-6:
                angles[i] = 0
            else:
                cos_theta = np.dot(v1, v2) / (norm1 * norm2)
                cos_theta = np.clip(cos_theta, -1.0, 1.0)
                # 角度变化量：直线是0度，直角拐弯大约是90度
                angle_rad = np.arccos(cos_theta) 
                angles[i] = np.degrees(angle_rad)
                
        return angles

    @staticmethod
    def _get_template_ratios(edges_def):
        """计算原模板每条边的长度占比"""
        lengths = []
        for edge in edges_def:
            pts = np.array(edge['controlPoints'])
            if len(pts) < 2:
                lengths.append(0)
                continue
            l = np.sum(np.sqrt(np.sum(np.diff(pts, axis=0)**2, axis=1)))
            lengths.append(l)
            
        total = sum(lengths)
        if total == 0: 
            return [1.0 / len(edges_def)] * len(edges_def)
        return [l / total for l in lengths]

    @staticmethod
    def _save_filled_contour_image(points, save_path, canvas_size=1024, oversample=4):
        """
        保存高分辨率填充图，以验证几何光滑度。
        将物理坐标归一化并映射到 canvas_size x canvas_size (默认1024) 的画布上。
        
        如果 canvas_size 较小 (如128)，则通过 oversample 绘制高分图后下采样来实现抗锯齿。
        """
        if points is None or len(points) == 0:
            return
            
        # 实际绘制尺寸
        draw_size = canvas_size * oversample

        # 1. 计算包围盒
        min_x, min_y = np.min(points, axis=0)
        max_x, max_y = np.max(points, axis=0)
        w, h = max_x - min_x, max_y - min_y
        
        if w == 0 or h == 0: return

        # 2. 归一化并留边 (Padding 10%)
        # 确保长边占 canvas 的 80%
        # draw_size 对应物理尺寸
        scale = (draw_size * 0.8) / max(w, h)
        
        # 居中偏移
        center_x_phys = (min_x + max_x) / 2
        center_y_phys = (min_y + max_y) / 2
        center_canvas = draw_size / 2
        
        vis_pts = []
        for p in points:
            # Y轴翻转：物理坐标Y向上，OpenCV Y向下
            # 映射公式：
            # X_new = (X_old - CX_old) * scale + CX_new
            # Y_new = CY_new - (Y_old - CY_old) * scale  (这里做了翻转)
            px = int((p[0] - center_x_phys) * scale + center_canvas)
            py = int(center_canvas - (p[1] - center_y_phys) * scale) 
            vis_pts.append([px, py])
            
        vis_pts = np.array(vis_pts, dtype=np.int32)
        
        # 3. 绘图 (黑底白实心)
        canvas_high = np.zeros((draw_size, draw_size), dtype=np.uint8)
        cv2.fillPoly(canvas_high, [vis_pts], 255)
        
        # 4. 下采样 (抗锯齿)
        if oversample > 1:
            canvas = cv2.resize(canvas_high, (canvas_size, canvas_size), interpolation=cv2.INTER_AREA)
        else:
            canvas = canvas_high
        
        # 4. 保存
        directory = os.path.dirname(save_path)
        if not os.path.exists(directory):
            os.makedirs(directory, exist_ok=True)
            
        cv2.imwrite(save_path, canvas)

    @classmethod
    def inject_shapes(cls, template_json_path, contour_map, output_path):
        """
        核心功能：读取模板，注入新轮廓，保存结果
        :param template_json_path: 原始 json 路径 (提供 stitches 和 edge IDs)
        :param contour_map: { 'panel_id': numpy_points }
        :param output_path: 保存路径
        """
        try:
            with open(template_json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except Exception as e:
            print(f"Error loading template JSON: {e}")
            return False, {}

        optimized_contours = {}

        for panel in data['panels']:
            pid = panel['id']
            
            # 检查是否有对应的新轮廓数据
            if pid not in contour_map or contour_map[pid] is None:
                continue
                
            raw_pts = contour_map[pid]
            perimeter = cv2.arcLength(raw_pts.astype(np.float32), True)

            # ---------------------------------------------------------
            # 策略：分段几何重构 (Segmented Geometric Reconstruction)
            # ---------------------------------------------------------

            # 1. 识别关键角点 (Corner Detection)
            # 使用较大的 epsilon (1.2%) 仅提取真正的结构性角点（如肩角、袖窿点）
            corners = cv2.approxPolyDP(raw_pts.astype(np.float32), 0.012 * perimeter, True).squeeze()
            
            # 2. 将角点映射回原始轮廓索引
            corner_indices = []
            if len(corners.shape) < 2: # 处理只剩一个点或shape不对的情况
                corner_indices = [0]
            else:
                for corner in corners:
                    # 寻找 raw_pts 中距离该角点最近的点的索引
                    dists = np.linalg.norm(raw_pts - corner, axis=1)
                    idx = np.argmin(dists)
                    corner_indices.append(idx)
            
            # 去重并排序
            corner_indices = sorted(list(set(corner_indices)))
            
            final_reconstructed_pts = []
            num_corners = len(corner_indices)
            
            if num_corners < 3:
                # 兜底：如果没找到角点，退化为原来的全局重采样
                final_reconstructed_pts = raw_pts
            else:
                # 3. 逐段处理
                for i in range(num_corners):
                    idx_curr = corner_indices[i]
                    idx_next = corner_indices[(i + 1) % num_corners]
                    
                    # 提取片段 (考虑数组跨越末尾的情况)
                    if idx_next > idx_curr:
                        segment = raw_pts[idx_curr : idx_next + 1]
                    else:
                        segment = np.vstack((raw_pts[idx_curr:], raw_pts[:idx_next + 1]))
                    
                    # 4. 判断类型：直线 OR 曲线？
                    is_line = False
                    if len(segment) < 5:
                        is_line = True
                    else:
                        p_start = segment[0]
                        p_end = segment[-1]
                        line_vec = p_end - p_start
                        line_len = np.linalg.norm(line_vec)
                        
                        if line_len < 1e-4: # 极短线段
                            is_line = True
                        else:
                            # 计算所有点到首尾连线的垂直距离 (Cross Product)
                            # d = |(x2-x1)(y1-y0) - (x1-x0)(y2-y1)| / len
                            # 简化：cross(p_end-p_start, p_curr-p_start)
                            vec_seg = segment - p_start
                            cross_prod = line_vec[0] * vec_seg[:, 1] - line_vec[1] * vec_seg[:, 0]
                            max_dev = np.max(np.abs(cross_prod)) / line_len
                            
                            # # 阈值：如果最大偏离度小于周长的 0.5%，认为是直线
                            # if max_dev < 0.005 * perimeter:
                            #     is_line = True
                             # ======== 关键修复 ========
                            # 使用相对阈值，而不是绝对周长长片段允许更大的弯曲度
                            segment_ratio = line_len / perimeter
                            
                            if segment_ratio < 0.05:  # 很短的分段
                                threshold = 0.005  # 严格
                            elif segment_ratio < 0.15:  # 中等分段
                                threshold = 0.015  # 中等
                            else:  # 长分段
                                threshold = 0.03  # 宽松
                            
                            # 增加R²判断
                            from scipy import stats
                            x = segment[:, 0]
                            y = segment[:, 1]
                            _, _, r_value, _, _ = stats.linregress(x, y)
                            r_squared = r_value**2
                            
                            # 同时满足两个条件才判断为直线
                            if max_dev < threshold and r_squared > 0.95:
                                is_line = True
                            else:
                                is_line = False
                    

                    # 5. 执行处理
                    if is_line:
                        # == 直线处理 ==
                        # 直接用首尾两点，强制拉直
                        processed_seg = np.array([segment[0], segment[-1]])
                        # 微量重采样以保证 ratio 切割精度
                        target_samples = max(5, int(len(segment)))
                        processed_seg = cls._resample_segment(processed_seg, num_samples=target_samples)
                        
                    else:
                        # == 曲线处理 ==
                        # 1. 重采样归一化密度
                        target_samples = max(20, int(len(segment) * 2.0)) 
                        seg_resampled = cls._resample_segment(segment, target_samples)
                        
                        # 2. 局部强力平滑 (Window 31)
                        seg_smoothed = cls._smooth_contour(seg_resampled, window_length=31, mode='interp')
                        
                        # 3. 强制锁定端点 (防止平滑导致角点微小移位)
                        seg_smoothed[0] = segment[0]
                        seg_smoothed[-1] = segment[-1]
                        
                        processed_seg = seg_smoothed

                    # 6. 拼装 (去重：前一段的尾是后一段的头)
                    if i == 0:
                        final_reconstructed_pts.extend(processed_seg)
                    else:
                        final_reconstructed_pts.extend(processed_seg[1:]) 

            # 转换为 numpy
            reconstructed_np = np.array(final_reconstructed_pts)

            # 统一全局密度 (保形重采样)
            resampled_pts = cls._resample_contour(reconstructed_np, num_samples=3000)
            
            # 【新增】平滑处理
            # 注意：分段处理已经完成了局部平滑，这里不需要再进行强力平滑
            # 仅做极微小的去噪即可 (Window 5) 或直接跳过
            # resampled_pts = cls._smooth_contour(resampled_pts, window_length=5)
            
            # 【修复1】：确保顺时针 (Style3D要求)
            resampled_pts = cls._ensure_cw(resampled_pts)
            
            # 2. 获取模板边的比例
            original_seq = panel['seqEdges'][0]
            original_edges = original_seq['edges']
            ratios = cls._get_template_ratios(original_edges)
            
            # 3. 按比例切分 (修复闭合性问题)
            new_edges_list = []
            
            # 构建闭合环 (Index 3000 == Index 0)
            total_pts = len(resampled_pts)
            closed_ring = np.vstack((resampled_pts, resampled_pts[0:1])) 
            
            # 计算每段的切割点索引
            cum_len = 0.0
            indices = [0]
            for r in ratios:
                cum_len += r * total_pts
                indices.append(int(round(cum_len)))
            indices[-1] = total_pts # 强制最后一点对齐
            
            for i in range(len(ratios)):
                start = indices[i]
                end = indices[i+1] # 下一段的起点
                
                # 保证共享顶点
                # 切片 closed_ring[start : end + 1] 包含 end 那个点
                segment = closed_ring[start : end + 1]
                
                # 极短边保护
                if len(segment) < 2:
                    p_start = closed_ring[start] if start < len(closed_ring) else closed_ring[-1]
                    p_end = closed_ring[end] if end < len(closed_ring) else closed_ring[0]
                    segment = np.array([p_start, p_end])

                # **复用原始 ID**
                edge_id = original_edges[i]['id']
                
                new_edges_list.append({
                    "id": edge_id,
                    "controlPoints": segment.tolist()
                })

            # 4. 更新 JSON 数据
            original_seq['edges'] = new_edges_list
            
            # 直接使用 resampled_pts (无重复点) 加上 z=0
            clean_vertices = []
            for p in resampled_pts:
                 clean_vertices.append([float(p[0]), float(p[1]), 0.0])
            original_seq['vertices'] = clean_vertices
            
            # 更新中心点
            cx, cy = np.mean(resampled_pts, axis=0)
            panel['center'] = [float(cx), float(cy), 0.0]
            
            # 记录优化后的轮廓
            optimized_contours[pid] = resampled_pts

        # 保存
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            
        return True, optimized_contours