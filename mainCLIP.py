import re
import time
import glob
import os
import sys
import torch
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import WandbLogger

from dataset.data_module import DataModule
from model.CLIP_Trainer import CLIP_Trainer
import pytorch_lightning as pl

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

def find_latest_checkpoint(folder):
    files = glob.glob(os.path.join(folder, "*.ckpt"))
    if not files:
        return None
    return max(files, key=os.path.getmtime)

def find_best_checkpoint(folder, monitor_metric="train_loss", mode="min"):
    files = glob.glob(os.path.join(folder, "*.ckpt"))
    if not files:
        return None

    best_file = None
    best_value = float('inf') if mode == "min" else float('-inf')

    pattern = re.compile(rf"{monitor_metric}=([-+]?\d*\.\d+|\d+)")

    for f in files:
        filename = os.path.basename(f)
        match = pattern.search(filename)

        if match:
            value = float(match.group(1))

            if mode == "min":
                if value < best_value:
                    best_value = value
                    best_file = f
            elif mode == "max":
                if value > best_value:
                    best_value = value
                    best_file = f

    if best_file:
        print(f"Best checkpoint found: {os.path.basename(best_file)} ({monitor_metric}={best_value})")
    else:
        print(f"No checkpoint found with metric '{monitor_metric}' in the name.")

    return best_file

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

    if ckpt_to_load:
        print("Loading model from checkpoint...")
        model = CLIP_Trainer.load_from_checkpoint(ckpt_to_load, dropout=DROPOUT, lr=LR, max_epochs=EPOCHS, dataset="flickr30k" if "flickr" in DATA_DIR.lower() else "coco")
        print(f"Checkpoint loaded: {ckpt_to_load}")
    else:
        print("Initializing model from scratch...")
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
        trainer.fit(model, datamodule=data_module)

    if TRAIN_MODEL:
        ckpt_for_test = "best"
    else:
        ckpt_for_test = ckpt_to_load
    trainer.test(model, datamodule=data_module, ckpt_path=ckpt_for_test, verbose=False)

if __name__ == '__main__':
    main()
