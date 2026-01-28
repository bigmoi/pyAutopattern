import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from omegaconf import OmegaConf
import argparse
from utils.utils import instantiate_from_config
import os
import datetime
from pytorch_lightning.loggers import TensorBoardLogger
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, StochasticWeightAveraging
from dataset.datasetinterface import DInterface


def load_config(cfg_path, overrides):
    cfg = OmegaConf.load(cfg_path)
    if overrides:
        dot = OmegaConf.from_dotlist(overrides)
        cfg = OmegaConf.merge(cfg, dot)
    return cfg

def make_logger(cfg):
    # cfg.logger 是 {target: ..., params: {...}} 的结构
    if "logger" in cfg and cfg.logger:
        try:
            return instantiate_from_config(cfg.logger)
        except Exception as e:
            print(f"[warn] instantiate logger from cfg failed: {e}. Fallback to TensorBoard.")
    # 兜底：TensorBoard
    run_time = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    name = cfg.get("configname", "run") + f"_{run_time}"
    return TensorBoardLogger(save_dir=os.path.abspath("./logs"), name=name)

#一个反安全补丁，实现令torch.load无视风险！训练！ 谨慎使用！！！⚠⚠⚠⚠
import torch
_real_torch_load = torch.load
def trusted_torch_load(*args, **kwargs):
    # 无论外面传不传，统统改成 weights_only=False（关闭安全模式）
    kwargs["weights_only"] = False
    return _real_torch_load(*args, **kwargs)
torch.load = trusted_torch_load

def main (args=None):
    cfg = load_config(args.configpath, args.overrides) #type: ignore
    logger = make_logger(cfg)
    dataset= DInterface(**cfg.dataset)
    # model= ModelInterface(model_config=cfg.model)
    model=instantiate_from_config(cfg.model)
    pl.seed_everything(cfg.get("seed_everything", 42))
    #  配置 EarlyStopping (早停)
    early_stop_callback = EarlyStopping(
        monitor='train/loss',      # 监控的指标
        min_delta=1e-6,               # 视为提升的最小变化量
        patience=10,                  # 容忍多少个 epoch 指标没有改善
        verbose=True,                 # 输出日志
        mode='min'                    # 'min' 表示指标越小越好
    )
    checkpoint_callback = ModelCheckpoint(
        monitor='train/loss',
        dirpath=os.path.join(logger.log_dir, "checkpoints"),
        filename=f'{cfg.get("configname", "run")}-{{epoch:02d}}-{{train/loss:.4f}}',
        save_top_k=3,
        mode='min',
        auto_insert_metric_name=False  # 关闭自动插入指标名称
    )
    last_ckpt_callback = ModelCheckpoint(
        monitor=None,             # 关键：设置为 None 表示不按指标排序，而是按时间顺序
        save_top_k=1,             # 保存最后 1 个
        dirpath=os.path.join(logger.log_dir, "checkpoints"),
        filename=f'{cfg.get("configname", "run")}-last-{{epoch:02d}}', # 添加 last 标识
        every_n_epochs=1          # 每个 epoch 尝试保存
    )
    trainer = pl.Trainer(
        max_epochs=cfg.trainer.get("max_epochs", 100),
        logger=logger,
        accelerator=cfg.trainer.get("accelerator", "cpu"),
        devices=cfg.trainer.get("devices", 1),
        precision=cfg.trainer.get("precision", 32),
        log_every_n_steps=cfg.trainer.get("log_every_n_steps", 10),
        gradient_clip_val=cfg.trainer.get("gradient_clip_val", 1.0),                # 梯度裁剪  防止梯度爆炸 ⭐
        gradient_clip_algorithm=cfg.trainer.get("gradient_clip_algorithm", "norm"), 
        callbacks=[checkpoint_callback, last_ckpt_callback, early_stop_callback,
                   StochasticWeightAveraging(swa_lrs=1e-3, swa_epoch_start=0.8)]        # 临时添加 SWA ⭐
    )

    print("Loaded config:")
    print(OmegaConf.to_yaml(cfg))
    if args.training=='True':
        if args.ckptpath:
            print(f"Loading model from checkpoint: {args.ckptpath}")
            trainer.fit(model, datamodule=dataset,ckpt_path=args.ckptpath)
        else:
            print("start training.")
            trainer.fit(model, datamodule=dataset)
    elif args.training=='False':
        if args.ckptpath is None and not cfg.get("configname") == "combinemodelconfig":
            raise ValueError("Testing mode requires --ckptpath to be specified.")
        print(f"Testing model from checkpoint: {args.ckptpath}")
        trainer.test(model, datamodule=dataset,ckpt_path=args.ckptpath)
    else:
        raise ValueError("--training must be True or False.")



if __name__ == "__main__":
    
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--configpath",
        type=str,
        required=True,
        help="Path to the config file."
    )
    parser.add_argument(
        "overrides",
        nargs="*",
        help="Optional list of key=value to override config values."
    )
    parser.add_argument(
        "--ckptpath",
        default=None,
        type=str,
        help="Path to the checkpoint file for testing."
    )
    parser.add_argument(
        "--training",
        default='False',
        type=str,
        help="Set to True for training mode, False for testing mode."
    )
    args = parser.parse_args()
    main(args)