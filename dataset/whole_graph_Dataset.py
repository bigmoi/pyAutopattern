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

        if not self.return_cond:
            return {"graph": data, "graph_idx": idx}

        # 这里按你的字段约定检查
        self._check_required(data, ["x", "y", "LPE", "cond_struct"])

        # 图对应的“条件数据”（按节点对齐）
        # x: [N,C,H,W]
        # y: [N]
        # LPE: [N,k]
        # cond_struct: [N,k2]
        cond = {
            "labelid": data.y.to(torch.long),
            "LPE": data.LPE.to(torch.float32),
            "cond_struct": data.cond_struct.to(torch.float32),
                }
        scales = torch.tensor(data.get('scales'), dtype=torch.float32)
        return {
            "features" : data.x,     # PyG Data（整图）
            "edges":data.edge_index,
            "cond": cond,      # 整图对应条件（通常按节点组织）
            "scales": scales,  
            "graph_idx": idx,
            "filename": data.get('file_name', f'graph_{idx}')
        }
