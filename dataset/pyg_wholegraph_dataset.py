from torch.utils.data import Dataset
import torch


class WholeGraphDataset(Dataset):
    """
    图级数据集：
      - 输入 .pt，内部包含 List[Data]（每个 Data 是一张图）
      - __len__ = 图数量
      - __getitem__(g_idx) 返回：
          graph: PyG Data（整图）
          cond:  该图的条件数据（通常是按节点组织的张量）
                image: [N,C,H,W]
                labelid: [N]
                LPE: [N,k]
                cond_struct: [N,k2]
          graph_idx: int
    """

    def __init__(self, datasetpath: str, return_cond: bool = True):
        super().__init__()

        obj = torch.load(datasetpath, map_location="cpu")

        # 读取 graphs/meta
        if isinstance(obj, dict) and "graphs" in obj:
            self.graphs = obj["graphs"]
            self.meta = obj.get("meta", {})
            
        else:
            raise ValueError("不支持的 .pt 格式：需要 dict(含graphs) 或 List[Data]")

        self.return_cond = return_cond

    def __len__(self):
        return len(self.graphs)

    @staticmethod
    def _check_required(data, keys):
        for k in keys:
            if not hasattr(data, k):
                raise AttributeError(f"Data 中不存在 {k}")

    def __getitem__(self, idx: int):
        data = self.graphs[idx]
            
        # 这里按字段约定检查
        self._check_required(data, ["x", "y", "LPE", "cond_struct",'scales'])
        # 图对应的“条件数据”（按节点对齐）
        raw_scales = data.get('scales')
        
        # 转化为 Tensor
        if not torch.is_tensor(raw_scales):
            scales_tensor = torch.tensor(raw_scales, dtype=torch.float32)
        else:
            scales_tensor = raw_scales.float()

        # 核心修复：强制形状为 [N, 1]
        # view(-1, 1) 会自动把 [N] 变成 [N, 1]
        # 如果长度不等于节点数，这里会报错，能帮你及早发现数据错误
        data.scales = scales_tensor.view(data.num_nodes, 1)

        if hasattr(data, 'x') and not hasattr(data, 'image'):
            data.image = data.x.to(torch.float32)
        data.labelid = data.y.to(torch.long)
        data.LPE = data.LPE.to(torch.float32)
        data.cond_struct = data.cond_struct.to(torch.float32)
        data.filename = data.get('file_name', f'graph_{idx}')
        data.graph_idx = torch.tensor([idx]) # 标量转为 tensor 方便 batch

        return data
