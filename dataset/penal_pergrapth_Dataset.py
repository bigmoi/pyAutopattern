from torch.utils.data import Dataset
import torch

class GarmentGraphDataset(Dataset):
    """
    图级数据集：
      - 输入 .pt，包含 List[Data]
      - __getitem__ 返回一张完整的图对象（PyG Data），包含所有结点信息和边信息。
      - 适用于 GNN 任务，需要用 PyG 的 DataLoader 进行 batching。
    """

    def __init__(self, datasetpath: str):
        super().__init__()

        # 1. 加载数据
        # 使用 trusted_load 防止安全警告 (如果需要)
        # obj = torch.load(datasetpath, map_location="cpu")
        
        # 你的环境之前用了自定义 torch.load，这里直接用 torch.load 即可，
        # 假设已经在 main.py 或 utils.py 中 patch 过了。
        obj = torch.load(datasetpath, map_location="cpu")

        # 2. 解析格式
        # 兼容 dict 格式 {"graphs": [...], "meta": ...} 或直接 list [...]
        if isinstance(obj, dict) and "graphs" in obj:
            self.graphs = obj["graphs"]
            self.meta = obj.get("meta", {})
        elif isinstance(obj, (list, tuple)):
            self.graphs = list(obj)
            self.meta = {}
        else:
            raise ValueError("不支持的 .pt 格式：需要 dict(含graphs) 或 List[Data]")
            
        print(f"Loaded {len(self.graphs)} graphs from {datasetpath}")

    def __len__(self):
        # 返回“图的个数”
        return len(self.graphs)

    def __getitem__(self, idx: int):
        # 直接返回 PyG Data 对象
        # PyTORCH GEOMETRIC 的 DataLoader 会自动处理 Data 对象的 Collate (Batching)
        
        data = self.graphs[idx]
        
        
        # 示例：确保数值类型为 float32
        if hasattr(data, "x"):
            data.x = data.x.to(torch.float32)
        if hasattr(data, "LPE"):
            data.LPE = data.LPE.to(torch.float32)
        if hasattr(data, "cond_struct"):
            data.cond_struct = data.cond_struct.to(torch.float32)
        if hasattr(data, "scales"):
            data.scales = data.scales.to(torch.float32)
            
        # 注意：
        # edge_index 必须是 long (int64) 类型
        if hasattr(data, "edge_index"):
            data.edge_index = data.edge_index.to(torch.long)
            
        return data
