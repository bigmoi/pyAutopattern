
import inspect
import importlib
import pickle as pkl
import pytorch_lightning as pl
from torch.utils.data import DataLoader
from torch_geometric.loader import DataLoader as GDataLoader
from torch.utils.data.sampler import WeightedRandomSampler
from utils.utils import instantiate_from_config

class DInterface(pl.LightningDataModule):
    """
    通用数据接口：
    - 根据 dataset 参数动态 import 对应的 Dataset 类；
    - setup() 时实例化 train/val/test 三个 Dataset；
    - 提供标准的 train_dataloader / val_dataloader / test_dataloader。

    假设：
      - 数据集文件在 data/ 目录下；
      - 文件名为 snake_case，例如 sequence_panel_garment_dataset.py
      - 文件里有同名 CamelCase 类，例如 SequencePanelGarmentDataset。
    """
    def __init__(self,
                 useGraphLoader: bool = False,
                 num_workers=8,
                 batch_size=32,
                 dataset_config : dict ={},# dataset 配置字典，例如 dict(target="dataset.SequencePanelGarmentDataset", params={...})
                 test_dataset_config : dict = None,# 可选，测试集配置字典
                 val_dataset_config : dict = None,# 可选，验证集配置字典
                 ):
        super().__init__()
        self.useGraphLoader = useGraphLoader
        self.num_workers = num_workers
        # self.dataset = dataset
        self.dataset_config = dataset_config
        self.batch_size = batch_size
        self.test_dataset_config = test_dataset_config
        self.val_dataset_config = val_dataset_config
        if dataset_config:    
            self.load_dataset_by_config()
        else:
            raise ValueError(' dataset_config must be provided.')
      

    def prepare_data(self) -> None:  
        return super().prepare_data()

    def setup(self, stage=None):
        # Assign train/val datasets for use in dataloaders
        if stage == 'fit' or stage is None:
            self.trainset = self.data_module
        
        # Assign test dataset for use in dataloader(s)
        if stage == 'test' or stage is None:
            self.testset = self.test_data_module


    def train_dataloader(self):
        if self.useGraphLoader:
            return GDataLoader(self.trainset, batch_size=self.batch_size, num_workers=self.num_workers, shuffle=True, pin_memory=True,
                persistent_workers=self.num_workers > 0)
        else:
            return DataLoader(self.trainset, batch_size=self.batch_size, num_workers=self.num_workers, shuffle=True, pin_memory=True,
                persistent_workers=self.num_workers > 0)

    def val_dataloader(self):

        if self.valset is None:
            return None
        if self.useGraphLoader:
            return GDataLoader(self.valset, batch_size=self.batch_size, num_workers=self.num_workers, shuffle=False, pin_memory=True,
                persistent_workers=self.num_workers > 0)
        else:
            return DataLoader(self.valset, batch_size=self.batch_size, num_workers=self.num_workers, shuffle=False, pin_memory=True,
                persistent_workers=self.num_workers > 0)
    def test_dataloader(self):
        if self.useGraphLoader:
            return GDataLoader(self.testset, batch_size=self.batch_size, num_workers=self.num_workers, shuffle=False, pin_memory=True,
                persistent_workers=self.num_workers > 0)
        else:
            return DataLoader(self.testset, batch_size=self.batch_size, num_workers=self.num_workers, shuffle=False, pin_memory=True,
                persistent_workers=self.num_workers > 0)

    def load_dataset_by_config(self):
        self.data_module=instantiate_from_config(self.dataset_config)
        if self.test_dataset_config is not None:
            self.test_data_module=instantiate_from_config(self.test_dataset_config)
        else:
            self.test_data_module=self.data_module
        if self.val_dataset_config is not None:
            self.valset=instantiate_from_config(self.val_dataset_config)
        else:
            self.valset=None
    
 