from torch.utils.data import Dataset
import torch



class GarmentGraphNodeDataset(Dataset):
    """
    结点级数据集：
      - 输入 .pt，内部包含 List[Data]（每个 Data 是一件衣服/一张图）
      - __getitem__ 返回一个结点的信息：
          gray_image: Tensor [C,H,W]
          text_label: str（如果 meta.id2label 存在）
          LPE: Tensor [k]
      - 额外返回 graph_idx / node_idx，方便你 debug 或按图聚合
    """

    def __init__(self, datasetpath: str):
        super().__init__()

        obj = torch.load(datasetpath, map_location="cpu")

        # 读取 graphs/meta
        if isinstance(obj, dict) and "graphs" in obj:
            self.graphs = obj["graphs"]
            self.meta = obj.get("meta", {})
        elif isinstance(obj, (list, tuple)):
            self.graphs = list(obj)
            self.meta = {}
        else:
            raise ValueError("不支持的 .pt 格式：需要 dict(含graphs) 或 List[Data]")

        # label 解码表（可选）
        self.id2label = self.meta.get("id2label", None)

        # 建立全局索引：global_node_idx -> (graph_idx, node_idx)
        self.index_map = []
        for g_idx, data in enumerate(self.graphs):
            n = int(data.num_nodes) if data.num_nodes is not None else 0
            for n_idx in range(n):
                self.index_map.append((g_idx, n_idx))
        print(len(self.index_map))
    def __len__(self):
        # 返回“结点数”
        
        return len(self.index_map)

    def _decode_label(self, y_id: int) -> str:
        if self.id2label is None:
            return str(y_id)
        if 0 <= y_id < len(self.id2label):
            return str(self.id2label[y_id])
        return str(y_id)

    def __getitem__(self, idx: int):
        g_idx, n_idx = self.index_map[idx]
        data = self.graphs[g_idx]

        # 1) node image
        # data.x: [N,C,H,W] -> 取一个结点: [C,H,W]
        if not hasattr(data, "x"):
            raise AttributeError("Data 中不存在 x")
        gray_image = data.x[n_idx].to(torch.float32)

        # 2) label（既返回 id，也可以返回 text）
        if not hasattr(data, "y"):
            raise AttributeError("Data 中不存在 y")
        y_id = int(data.y[n_idx].item())
        # text_label = self._decode_label(y_id)

        # 3) LPE: [N,k] -> [k]
        if not hasattr(data, "LPE"):
            raise AttributeError("Data 中不存在 LPE")
        LPE = data.LPE[n_idx].to(torch.float32)
        if not hasattr(data, "cond_struct"):
            raise AttributeError("Data 中不存在 cond_struct")
        cond_struct = data.cond_struct[n_idx].to(torch.float32) 
        #
        scales = data.scales[n_idx].to(torch.float32)

        # 返回（可以按需删减/增加）
        return {
            "image": gray_image,       # Tensor [C,H,W]
            "labelid": y_id,       # int
            "LPE": LPE,                # Tensor [k]
            "cond_struct": cond_struct, # Tensor [k]
            "scales": scales,             # Tensor [1]
        }
