import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from models.basevae import Encoder, Decoder, DiagonalGaussianDistribution
import numpy as np

class AutoencoderKL(pl.LightningModule):
    """
    Standard KL-VAE implementation compatible with Latent Diffusion Models (LDM).
    Encodes 128x128 images into latent space and decodes them back.
    """
    def __init__(self,
                 model_config=None
                 ):
        super().__init__()
        
        # Determine configuration
        if model_config is not None:
             # If instantiated via main.py using yaml config
             self.lr = model_config.get("lr", 1e-4)
             self.embed_dim = model_config.get("embed_dim", 64)
             # Extract Encoder/Decoder specific params
             self.resolution = model_config.get("resolution", 128)
             self.in_channels = model_config.get("in_channels", 1)
             self.out_ch = model_config.get("out_ch", 1)
             self.ch = model_config.get("ch", 32)
             self.ch_mult = model_config.get("ch_mult", [1, 2, 2, 4])
             self.num_res_blocks = model_config.get("num_res_blocks", 2)
             self.attn_resolutions = model_config.get("attn_resolutions", [])
             self.dropout = model_config.get("dropout", 0.0)
             self.kl_weight = model_config.get("kl_weight", 1e-6)
        else:
            raise ValueError("model_config must be provided for AutoencoderKL")


        # Encoder
        self.encoder = Encoder(
            ch=self.ch,
            out_ch=self.out_ch,
            ch_mult=self.ch_mult,
            num_res_blocks=self.num_res_blocks,
            attn_resolutions=self.attn_resolutions,
            dropout=self.dropout,
            in_channels=self.in_channels,
            resolution=self.resolution,
            z_channels=self.embed_dim,
            double_z=True
        )

        # Decoder
        self.decoder = Decoder(
            ch=self.ch,
            out_ch=self.out_ch,
            ch_mult=self.ch_mult,
            num_res_blocks=self.num_res_blocks,
            attn_resolutions=self.attn_resolutions,
            dropout=self.dropout,
            in_channels=self.in_channels,
            resolution=self.resolution, # This might need to be adjusted based on depth
            z_channels=self.embed_dim
        )
        
        # Quantization / Projection Layers
        # Encoder outputs 2*embed_dim (mean, logvar)
        self.quant_conv = torch.nn.Conv2d(2 * self.embed_dim, 2 * self.embed_dim, 1)
        # Decoder inputs embed_dim
        self.post_quant_conv = torch.nn.Conv2d(self.embed_dim, self.embed_dim, 1)
        if model_config.get("loss_type")=="l1":
            self.loss_fn = F.l1_loss
        else:
            self.loss_fn = F.mse_loss

    def init_from_ckpt(self, path, ignore_keys=list()):
        sd = torch.load(path, map_location="cpu")
        if "state_dict" in sd:
            sd = sd["state_dict"]
        keys = list(sd.keys())
        for k in keys:
            for ik in ignore_keys:
                if k.startswith(ik):
                    print("Deleting key {} from state_dict.".format(k))
                    del sd[k]
        self.load_state_dict(sd, strict=False)
        print(f"Restored from {path}")

    def encode(self, x):
        h = self.encoder(x)
        moments = self.quant_conv(h)
        posterior = DiagonalGaussianDistribution(moments)
        return posterior

    def decode(self, z):
        z = self.post_quant_conv(z)
        dec = self.decoder(z)
        return dec

    def forward(self, input, sample_posterior=True):
        posterior = self.encode(input)
        if sample_posterior:
            z = posterior.sample()
        else:
            z = posterior.mode()
        dec = self.decode(z)
        return dec, posterior

    def training_step(self, batch, batch_idx):
        if isinstance(batch, dict):
             x = batch["image"]
        else:
             # Assuming list from GarmentGraphNodeDataset where x is index 0
             x = batch[0]
        
        #将二值图x0，1映射到[-1,1]区间
        x = x * 2.0 - 1.0
        reconstructions, posterior = self(x)
        
        # Reconstruction Loss (L1 or L2)
        rec_loss = self.loss_fn(reconstructions, x, reduction='mean')
        
        # KL Divergence Loss
        kl_loss = torch.mean(posterior.kl())
        
        # Total Loss
        loss = rec_loss + self.kl_weight * kl_loss
        
        self.log("train/loss", loss, prog_bar=True)
        self.log("train/rec_loss", rec_loss, prog_bar=True)
        self.log("train/kl_loss", kl_loss, prog_bar=True)
        
        return loss

    def validation_step(self, batch, batch_idx):
        if isinstance(batch, dict):
             x = batch["image"]
        else:
             x = batch[0]
        x = x * 2.0 - 1.0
             
        reconstructions, posterior = self(x)
        
        rec_loss = self.loss_fn(reconstructions, x, reduction='mean')
        kl_loss = torch.mean(posterior.kl())
        loss = rec_loss + self.kl_weight * kl_loss
        
        self.log("val/loss", loss)
        self.log("val/rec_loss", rec_loss)
        self.log("val/kl_loss", kl_loss) 
        self.log("val/latent_std",posterior.sample().std ().item())
        if batch_idx == 0 and self.global_rank == 0:
            self.log_images(x, reconstructions)
            
    def configure_optimizers(self):
        lr = self.lr
        opt = torch.optim.Adam(list(self.encoder.parameters())+
                               list(self.decoder.parameters())+
                               list(self.quant_conv.parameters())+
                               list(self.post_quant_conv.parameters()),
                               lr=lr, betas=(0.9, 0.999))
        return opt

    def log_images(self, x, recon_x):
        # Helper to log images to tensorboard or save locally
        try:
            import os
            import torchvision
            save_dir = os.path.join(self.logger.save_dir, "vae_vis")
            os.makedirs(save_dir, exist_ok=True)
            
            # Select first 8 images
            n = min(x.shape[0], 8)
            x_vis = (x[:n] + 1.0) / 2.0
            recon_vis = (recon_x[:n] + 1.0) / 2.0
            
            comparison = torch.cat([x_vis, recon_vis])
            save_path = os.path.join(save_dir, f"epoch_{self.current_epoch}.png")
            torchvision.utils.save_image(comparison, save_path, nrow=n, padding=2)
        except Exception as e:
            print(f"Failed to log images: {e}")
