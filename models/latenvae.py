
import pytorch_lightning as pl
import torch
from .basevae import Encoder, Decoder

class latenvae(pl.LightningModule):
    def __init__(self, model_config: dict):
        super().__init__()
        
        self.encoder=Encoder(**model_config['encoder_params'])
        self.decoder=Decoder(**model_config['decoder_params'])


    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded
    
    def training_step(self, batch, batch_idx):
        x, y = batch
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        loss = pl.functional.mse_loss(decoded, y)
        self.log('train/loss', loss)
        return loss
    
    def test_step(self,batch,batch_idx):
        #在测试时实现图像可视化，使用plt保存图像到指定目录
        pass 
    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=1e-3)
        return optimizer
    