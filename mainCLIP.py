import time
import os
import sys
import torch
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import WandbLogger

from dataset.data_module import DataModule
from model.CLIP_Trainer import CLIP_Trainer
import pytorch_lightning as pl

from utils.checkpoints import find_latest_checkpoint, find_best_checkpoint

CHECKPOINT_FOLDER = r"checkpoints/CLIP/Flickr"
LOAD_LAST_CHECKPOINT = False   # True per cercare l'ultimo .ckpt in CHECKPOINT_FOLDER
LOAD_BEST_CHECKPOINT = True   # True per cercare il miglior .ckpt in CHECKPOINT_FOLDER (sovrascrive LOAD_LAST_CHECKPOINT)
CKPT_PATH = None               # percorso manuale a un .ckpt, es. r"C:\path\to\model.ckpt"
TRAIN_MODEL = False             # True per eseguire trainer.fit (se LOAD_FOR_FINETUNE True allora viene usato)

DATA_DIR = r"B:\Dataset\COCO2014\processed_data"
BATCH_SIZE = 2048
EPOCHS = 100
LR = 1e-4
DROPOUT = 0.35

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def main():
    ckpt_to_load = None
    if CKPT_PATH:
        ckpt_to_load = CKPT_PATH
    elif LOAD_LAST_CHECKPOINT:
        ckpt_to_load = find_latest_checkpoint(CHECKPOINT_FOLDER)
    elif LOAD_BEST_CHECKPOINT:
        ckpt_to_load = find_best_checkpoint(CHECKPOINT_FOLDER, monitor_metric="val_R@1", mode="max")

    if ckpt_to_load and not os.path.isfile(ckpt_to_load):
        print(f"Checkpoint not found: {ckpt_to_load}")
        sys.exit(1)

    data_module = DataModule(data_dir=DATA_DIR, batch_size=BATCH_SIZE, num_workers=0)

    print("Initializing model architecture...")
    model = CLIP_Trainer(dropout=DROPOUT, lr=LR, max_epochs=EPOCHS, dataset="flickr30k" if "flickr" in DATA_DIR.lower() else "coco")

    wandb_logger = WandbLogger(
        project="VMSST-Multimodal",
        entity="federiko98-sapienza-universit-di-roma",
        name="CLIP" + time.strftime("%Y-%m-%d_%H-%M-%S"),
        id=str(time.time()),
        config={
           "epochs": EPOCHS,
           "batch_size": BATCH_SIZE,
           "optimizer": "AdamW",
           "learning_rate": LR,
        },
        log_model=False
    ) if TRAIN_MODEL else None

    checkpoint_callback = ModelCheckpoint(
        dirpath=CHECKPOINT_FOLDER,
        filename="v1-{epoch:02d}-{val_R@1:.2f}",
        monitor="val_R@1",
        mode="max",
        save_top_k=5,
        verbose=True,
    )

    early_stop_callback = EarlyStopping(
        monitor="val_R@1",
        patience=20,
        mode="max",
        verbose=True,
    )

    trainer = pl.Trainer(
        max_epochs=EPOCHS,
        accelerator=DEVICE,
        devices=1,
        callbacks=[checkpoint_callback, early_stop_callback],
        logger=wandb_logger,
        precision=32,
    )

    if TRAIN_MODEL:
        if ckpt_to_load:
            print(f"Resuming training from checkpoint: {ckpt_to_load}")
        else:
            print("Starting training from scratch.")
            
        trainer.fit(model, datamodule=data_module, ckpt_path=ckpt_to_load)
        
        print("Testing best model from this training run...")
        trainer.test(model, datamodule=data_module, ckpt_path="best", verbose=False)
    else:
        if not ckpt_to_load:
            print("Error: For testing only (TRAIN_MODEL=False), a checkpoint must be specified.")
            sys.exit(1)
            
        print(f"Testing model loaded from: {ckpt_to_load}")
        trainer.test(model, datamodule=data_module, ckpt_path=ckpt_to_load, verbose=False)

if __name__ == '__main__':
    main()
