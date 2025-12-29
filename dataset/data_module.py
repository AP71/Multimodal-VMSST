import torch
import os
from torch.utils.data import TensorDataset, DataLoader
import pytorch_lightning as pl


class DataModule(pl.LightningDataModule):
    def __init__(self, data_dir="processed_data", batch_size=64, num_workers=0, max_samples=None):
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.max_samples = max_samples

    def setup(self, stage=None):
        if stage == "fit" or stage is None:
            print("Loading TRAIN data into RAM...")
            train_imgs = torch.load(os.path.join(self.data_dir, 'train_imgs.pt'))
            train_txts = torch.load(os.path.join(self.data_dir, 'train_txts.pt'))
            train_toks = torch.load(os.path.join(self.data_dir, 'train_tokens.pt'))

            if self.max_samples is not None:
                print(f"Loading TRAIN dataset with {self.max_samples} samples.")
                train_imgs = train_imgs[:self.max_samples]
                train_txts = train_txts[:self.max_samples]
                train_toks = train_toks[:self.max_samples]

            self.train_dataset = TensorDataset(train_imgs, train_txts, train_toks)

            print("Loading VAL data into RAM...")
            val_imgs = torch.load(os.path.join(self.data_dir, 'val_imgs.pt'))
            val_txts = torch.load(os.path.join(self.data_dir, 'val_txts.pt'))
            val_toks = torch.load(os.path.join(self.data_dir, 'val_tokens.pt'))
            self.val_dataset = TensorDataset(val_imgs, val_txts, val_toks)

        # --- 2. Carica TEST ---
        if stage == "test" or stage is None:
            print("Loading TEST data into RAM...")
            test_imgs = torch.load(os.path.join(self.data_dir, 'test_imgs.pt'))
            test_txts = torch.load(os.path.join(self.data_dir, 'test_txts.pt'))
            test_toks = torch.load(os.path.join(self.data_dir, 'test_tokens.pt'))

            self.test_dataset = TensorDataset(test_imgs, test_txts, test_toks)

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers, pin_memory=True)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers, pin_memory=True)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers)