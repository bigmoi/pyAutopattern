import torch
from torch.utils.data import Dataset
import json
import cv2
import numpy as np

class PatternDataset(Dataset):
    def __init__(self, json_path, transform=None):
        # 1. 初始化时，只加载几 MB 的 JSON 文本，完全不占内存
        with open(json_path, 'r') as f:
            self.metadata = json.load(f)
        
        self.transform = transform

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        item = self.metadata[idx]
        # 2. 【关键】用到这一条数据时，才从硬盘读图片
        # 这样内存里永远只有 batch_size * 图片大小 的占用量
        image = cv2.imread(item['img_path'], cv2.IMREAD_GRAYSCALE) # 以灰度模式读取
        
        # 此时 image 是 uint8 [0, 255]，shape 为 (H, W)
        image = image.astype(np.float32) / 127.5 - 1.0  # [0, 255] -> [-1.0, 1.0]
        
        # 增加 Channel 维度 -> (1, H, W) -> (3, H, W) 适配 VAE
        image = torch.from_numpy(image).unsqueeze(0).repeat(3, 1, 1)
        image= image.to(torch.float32)
        
        # 转换向量数据
        labelid = torch.tensor(item['labelid'], dtype=torch.long)
        lpe = torch.tensor(item['LPE'], dtype=torch.float32)
        cond_struct = torch.tensor(item['cond_struct'], dtype=torch.float32)
        scale = torch.tensor(item.get('scale', 1.0), dtype=torch.float32)
        return {
            "image": image, # 或者是处理后的 tensor
            "labelid": labelid,
            "LPE": lpe,
            "cond_struct": cond_struct,
            "scale": scale

        }