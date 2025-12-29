import re
import time
import glob
import os
import sys
import torch
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import WandbLogger
from dataset.data_module import DataModule
from model.MultimodalVMSST_Trainer import MultimodalVMSST_Trainer
import pytorch_lightning as pl

CHECKPOINT_FOLDER = r"checkpoints/VMSST/COCO"
LOAD_LAST_CHECKPOINT = False   # True to load the latest .ckpt in CHECKPOINT_FOLDER
LOAD_BEST_CHECKPOINT = True   # True to find the best .ckpt in CHECKPOINT_FOLDER (overrides LOAD_LAST_CHECKPOINT)
CKPT_PATH = None               # Manual path to a .ckpt, e.g. r"C:\path\to\model.ckpt"
TRAIN_MODEL = False             # True to run trainer.fit (if LOAD_FOR_FINETUNE True then this is used)

DATA_DIR = r"B:\Dataset\COCO2014\processed_data"
BATCH_SIZE = 64
ENCODER_HIDDEN_DIM = 1024
DECODER_HIDDEN_DIM = 2048
EPOCHS = 50
LR = 0.0001342168875177299 # 0.001 for the original VMSST
LAMBDA = 0.004408307442352509 # 0.025 for the original VMSST
BETA = 0.013797835129752734 # 0.025 for the original VMSST
WARM_UP_EPOCHS = 10 # 10 # 0 for the original VMSST
NOISE_DROPOUT = 0.36877118939867115 # 0 for the original VMSST
DROPOUT = 0.12224602991656588
WD = 0.01
WA = 1.1802059810989627 # 1 for the original VMSST
WP = 7.021105107647009 # 0 for the original VMSST

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def find_latest_checkpoint(folder):
    files = glob.glob(os.path.join(folder, "*.ckpt"))
    if not files:
        return None
    return max(files, key=os.path.getmtime)


def find_best_checkpoint(folder, monitor_metric="train_loss", mode="min"):
    """
    Trova il miglior checkpoint in una cartella basandosi sul nome del file.

    Args:
        folder (str): Percorso della cartella checkpoints.
        monitor_metric (str): La metrica scritta nel nome del file (es. 'val_loss', 'val_f1').
        mode (str): 'min' se cerchi il valore più basso (es. loss),
                    'max' se cerchi il più alto (es. accuracy, f1).
    """
    # Trova tutti i file .ckpt
    files = glob.glob(os.path.join(folder, "*.ckpt"))
    if not files:
        return None

    best_file = None
    # Imposta il valore iniziale al "peggiore" possibile
    best_value = float('inf') if mode == "min" else float('-inf')

    # Regex per trovare il numero dopo il nome della metrica
    # Cerca: nome_metrica=numero (gestisce interi e float)
    pattern = re.compile(rf"{monitor_metric}=([-+]?\d*\.\d+|\d+)")

    for f in files:
        filename = os.path.basename(f)
        match = pattern.search(filename)

        if match:
            # Estrai il valore numerico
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
        print(f"Miglior checkpoint trovato: {os.path.basename(best_file)} ({monitor_metric}={best_value})")
    else:
        print(f"Nessun checkpoint trovato con la metrica '{monitor_metric}' nel nome.")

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
        model = MultimodalVMSST_Trainer.load_from_checkpoint(
            ckpt_to_load,
            input_dim=1024,
            latent_dim=512,
            encoder_hidden_dim=ENCODER_HIDDEN_DIM,
            decoder_hidden_dim=DECODER_HIDDEN_DIM,
            lambda_elbo=LAMBDA,
            beta_kl=BETA,
            warmup_epochs=WARM_UP_EPOCHS,
            lr=LR,
            noise_dropout=NOISE_DROPOUT,
            dropout=DROPOUT,
            weight_decay=WD,
            weight_alignment=WA,
            weight_pure=WP,
            max_epochs=EPOCHS,
            dataset="flickr30k" if "flickr" in DATA_DIR.lower() else "coco"
        )
        print(f"Checkpoint loaded: {ckpt_to_load}")
    else:
        print("Initializing model from scratch...")
        model = MultimodalVMSST_Trainer(
            input_dim=1024,
            latent_dim=512,
            encoder_hidden_dim=ENCODER_HIDDEN_DIM,
            decoder_hidden_dim=DECODER_HIDDEN_DIM,
            lambda_elbo=LAMBDA,
            beta_kl=BETA,
            warmup_epochs=WARM_UP_EPOCHS,
            lr=LR,
            noise_dropout=NOISE_DROPOUT,
            dropout=DROPOUT,
            weight_decay=WD,
            weight_alignment=WA,
            weight_pure=WP,
            max_epochs=EPOCHS
        )

    wandb_logger = WandbLogger(
        project="VMSST-Multimodal",
        entity="federiko98-sapienza-universit-di-roma",
        name="VMSST" + time.strftime("%Y-%m-%d_%H-%M-%S"),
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
        mode="max",  # Maximize R@1
        save_top_k=5,
        verbose=True,
    )

    early_stop_callback = EarlyStopping(
        monitor="val_R@1",
        patience=10,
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
