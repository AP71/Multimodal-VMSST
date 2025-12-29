import pytorch_lightning as pl
import torch

from model.CLIP import CLIPModel
from utils.eval_metrics import compute_retrieval_metrics, \
    compute_bidirectional_retrieval, compute_coco_1k_metrics, compute_semantic_similarity
from utils.results import print_results
from utils.visualize_latent import plot_tsne_and_log_CLIP


class CLIP_Trainer(pl.LightningModule):
    def __init__(
            self,
            input_dim_img: int = 1024,
            input_dim_txt: int = 1024,
            embed_dim: int = 512,
            dropout: float = 0.1,
            lr: float = 1e-4,
            weight_decay: float = 1e-4,
            max_epochs: int = 30,
            dataset: str = "coco"
    ):
        super().__init__()
        self.save_hyperparameters()

        self.model = CLIPModel(
            input_dim_img=input_dim_img,
            input_dim_txt=input_dim_txt,
            embed_dim=embed_dim,
            dropout=dropout
        )

    def forward(self, img_feats, txt_feats):
        return self.model(img_feats, txt_feats)

    def training_step(self, batch, batch_idx):
        img_feats, txt_feats, _ = batch

        img_emb, txt_emb = self(img_feats, txt_feats)

        loss = self.model.compute_loss(img_emb, txt_emb)

        self.log('train_loss', loss, prog_bar=True)
        self.log('temperature', self.model.logit_scale.exp())

        return loss

    def on_validation_start(self):
        self.val_img_embeds = []
        self.val_txt_embeds = []

    def validation_step(self, batch, batch_idx):
        img_feats, txt_feats, _ = batch

        img_emb, txt_emb = self(img_feats, txt_feats)

        loss = self.model.compute_loss(img_emb, txt_emb)

        self.val_img_embeds.append(img_emb)
        self.val_txt_embeds.append(txt_emb)

        self.log('val_loss', loss, prog_bar=True)

        return loss

    def on_validation_epoch_end(self):
        if not self.val_img_embeds or not self.val_txt_embeds:
            return

        all_img = torch.cat(self.val_img_embeds, dim=0)
        all_txt = torch.cat(self.val_txt_embeds, dim=0)

        all_img = all_img.to(self.device)
        all_txt = all_txt.to(self.device)

        try:
            retrieval_res = compute_retrieval_metrics(all_img, all_txt, k_values=[1, 5, 10])

            self.log('val_R@1', retrieval_res['R@1'], prog_bar=True)

            print("\n=== VALIDATION RESULTS ===")
            print(f"R@1: {retrieval_res['R@1']:.2f}% | R@5: {retrieval_res['R@5']:.2f}% | R@10: {retrieval_res['R@10']:.2f}%")
            print("==========================\n")

        except Exception as e:
            print(f"Error while computing validation metrics: {e}")

        self.val_img_embeds.clear()
        self.val_txt_embeds.clear()

    def on_test_start(self):
        self.test_img_embeds = []
        self.test_txt_embeds = []

    def test_step(self, batch, batch_idx):
        img_feats, txt_feats, _ = batch

        img_emb, txt_emb = self(img_feats, txt_feats)

        self.test_img_embeds.append(img_emb)
        self.test_txt_embeds.append(txt_emb)

    def on_test_epoch_end(self):
        if len(self.test_img_embeds) == 0:
            return

        all_img = torch.cat(self.test_img_embeds, dim=0)
        all_txt = torch.cat(self.test_txt_embeds, dim=0)

        all_img = all_img.to(self.device)
        all_txt = all_txt.to(self.device)

        ret_metrics = compute_bidirectional_retrieval(all_img, all_txt, k_values=[1, 5, 10])
        self.log_dict(ret_metrics)

        if self.hparams.dataset.lower() == "coco":
            res_1k = compute_coco_1k_metrics(all_img, all_txt, k_values=[1, 5, 10])
            self.log_dict(res_1k)

        sim_res = compute_semantic_similarity(all_img, all_txt)
        self.log_dict(sim_res)

        print_results(sim_res, ret_metrics, res_1k=res_1k if self.hparams.dataset.lower() == "coco" else None,
                      dataset_name="MS-COCO" if self.hparams.dataset.lower() == "coco" else "Flickr30k")

        latents_for_pca = {
            "sem_img": all_img.cpu().detach().numpy(),
            "sem_txt": all_txt.cpu().detach().numpy(),
        }

        plot_tsne_and_log_CLIP(latents_for_pca, dim=2, max_points=3000)

        self.test_img_embeds.clear()
        self.test_txt_embeds.clear()

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
            betas=(0.9, 0.999)
        )

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.hparams.max_epochs,
            eta_min=1e-6
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "monitor": "val_loss"
            },
        }