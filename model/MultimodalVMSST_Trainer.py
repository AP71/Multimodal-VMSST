import pytorch_lightning as pl
import torch
import torch.nn.functional as F

from model.MultimodalVMSST import MultimodalVMSST
from utils.eval_metrics import compute_retrieval_metrics, compute_semantic_similarity, \
    compute_bidirectional_retrieval, compute_coco_1k_metrics
from utils.results import print_results
from utils.visualize_latent import plot_tsne_and_log


class MultimodalVMSST_Trainer(pl.LightningModule):
    def __init__(self,
                 input_dim=1024,
                 latent_dim=512,
                 encoder_hidden_dim= 1024,
                 decoder_hidden_dim= 1024,
                 lr=1e-4,
                 warmup_epochs=6,
                 dropout=0.1,
                 noise_dropout=1,
                 weight_decay=1e-3,
                 lambda_elbo=0.025,
                 beta_kl=1.0,
                 weight_alignment=0.5,
                 weight_pure=100.0,
                 max_epochs=50,
                 dataset="coco"):
        super().__init__()
        self.save_hyperparameters()

        self.model = MultimodalVMSST(input_dim, latent_dim, encoder_hidden_dim, decoder_hidden_dim, dropout)

    def forward(self, img_feats, txt_feats):
        return self.model(img_feats, txt_feats)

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

    def _compute_kl(self, mu, logvar):
        logvar = torch.clamp(logvar, max=10)
        return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / mu.size(0)

    def recon_loss_fn(self, pred, target):
        pred_n = F.normalize(pred, p=2, dim=-1)
        target_n = F.normalize(target, p=2, dim=-1)
        return 1.0 - (pred_n * target_n).sum(dim=-1).mean()

    def get_noise_dropout(self):
        if float(self.current_epoch) < 5:
            return self.hparams.noise_dropout
        return 0.0

    def compute_kl(self, out):
        kl_loss = (
                self._compute_kl(out['mu_sem_txt'], out['logvar_sem_txt']) +
                self._compute_kl(out['mu_noise_txt'], out['logvar_noise_txt']) +
                self._compute_kl(out['mu_sem_img'], out['logvar_sem_img'])+
                self._compute_kl(out['mu_noise_img'], out['logvar_noise_img'])
        )

        warmup = max(1, int(self.hparams.warmup_epochs))
        epoch = float(self.current_epoch)
        target_beta = float(self.hparams.beta_kl)
        start_beta = 1e-6

        if epoch >= warmup:
            current_beta = target_beta
        else:
            progress = epoch / warmup
            current_beta = start_beta + (target_beta - start_beta) * progress
        return current_beta * kl_loss


    def training_step(self, batch, batch_idx):
        real_img_feats, real_txt_feats, _ = batch

        out = self.model(real_img_feats, real_txt_feats)

        dropout_p = self.get_noise_dropout()

        z_noise_img_in = out['z_noise_img'].clone()
        z_noise_txt_in = out['z_noise_txt'].clone()

        if torch.rand(1).item() < dropout_p:
            z_noise_img_in = torch.zeros_like(z_noise_img_in)

        if torch.rand(1).item() < dropout_p:
            z_noise_txt_in = torch.zeros_like(z_noise_txt_in)

        z_self_img = torch.cat([out['z_sem_img'], z_noise_img_in], dim=-1)
        pred_img_self = self.model.decode_image_vec(z_self_img)
        loss_self_img = self.recon_loss_fn(pred_img_self, real_img_feats)

        z_self_txt = torch.cat([out['z_sem_txt'], z_noise_txt_in], dim=-1)
        pred_txt_self = self.model.decode_text_vec(z_self_txt)
        loss_self_txt = self.recon_loss_fn(pred_txt_self, real_txt_feats)

        loss_kl = self.compute_kl(out)

        loss_elbo = loss_self_img + loss_self_txt

        z_cross_img = torch.cat([out['mu_sem_txt'], z_noise_img_in], dim=-1)
        pred_img_cross = self.model.decode_image_vec(z_cross_img)
        loss_cross_img = self.recon_loss_fn(pred_img_cross, real_img_feats)

        z_cross_txt = torch.cat([out['mu_sem_img'], z_noise_txt_in], dim=-1)
        pred_txt_cross = self.model.decode_text_vec(z_cross_txt)
        loss_cross_txt = self.recon_loss_fn(pred_txt_cross, real_txt_feats)

        loss_cross_total = loss_cross_img + loss_cross_txt

        loss_align = self.recon_loss_fn(out['mu_sem_img'], out['mu_sem_txt'])
        weight_align = self.hparams.weight_alignment


        z_zeros_img = torch.zeros_like(out['z_noise_img'])
        z_zeros_txt = torch.zeros_like(out['z_noise_txt'])
        z_pure_img_input = torch.cat([out['z_sem_img'], z_zeros_img], dim=-1)
        z_pure_txt_input = torch.cat([out['z_sem_txt'], z_zeros_txt], dim=-1)
        pred_img_pure = self.model.decode_image_vec(z_pure_img_input)
        pred_txt_pure = self.model.decode_text_vec(z_pure_txt_input)
        loss_pure_img = self.recon_loss_fn(pred_img_pure, real_img_feats)
        loss_pure_txt = self.recon_loss_fn(pred_txt_pure, real_txt_feats)
        loss_pure_total = loss_pure_img + loss_pure_txt
        weight_pure = self.hparams.weight_pure

        total_loss = loss_cross_total + \
                     (self.hparams.lambda_elbo * loss_elbo) + \
                     (loss_kl) + \
                     (weight_align * loss_align) + \
                     (weight_pure * loss_pure_total)

        self.log("learning_rate", self.trainer.optimizers[0].param_groups[0]['lr'])
        self.log("loss_self_img", loss_self_img)
        self.log("loss_self_txt", loss_self_txt)
        self.log("loss_cross_img", loss_cross_img)
        self.log("loss_cross_txt", loss_cross_txt)
        self.log("loss_align", loss_align)
        self.log('train_loss', total_loss, prog_bar=True)
        self.log('kl', loss_kl)

        return total_loss

    def on_validation_start(self):
        self.val_img_embeds = []
        self.val_txt_embeds = []


    def validation_step(self, batch, batch_idx):
        real_img_feats, real_txt_feats, _ = batch

        out = self.model(real_img_feats, real_txt_feats)

        z_self_img = torch.cat([out['z_sem_img'], out['z_noise_img']], dim=-1)
        pred_img_self = self.model.decode_image_vec(z_self_img)
        loss_self_img = self.recon_loss_fn(pred_img_self, real_img_feats)

        z_self_txt = torch.cat([out['z_sem_txt'], out['z_noise_txt']], dim=-1)
        pred_txt_self = self.model.decode_text_vec(z_self_txt)
        loss_self_txt = self.recon_loss_fn(pred_txt_self, real_txt_feats)

        z_cross_img = torch.cat([out['mu_sem_txt'], out['z_noise_img']], dim=-1)
        pred_img_cross = self.model.decode_image_vec(z_cross_img)
        loss_cross_img = self.recon_loss_fn(pred_img_cross, real_img_feats)

        z_cross_txt = torch.cat([out['mu_sem_img'], out['z_noise_txt']], dim=-1)
        pred_txt_cross = self.model.decode_text_vec(z_cross_txt)
        loss_cross_txt = self.recon_loss_fn(pred_txt_cross, real_txt_feats)

        loss_align = self.recon_loss_fn(out['mu_sem_img'], out['mu_sem_txt'])

        z_pure_img = torch.cat([out['z_sem_img'], torch.zeros_like(out['z_noise_img'])], dim=-1)
        pred_pure_img = self.model.decode_image_vec(z_pure_img)
        loss_pure_img = self.recon_loss_fn(pred_pure_img, real_img_feats)

        loss_kl = self.compute_kl(out)
        loss_elbo = loss_self_img + loss_self_txt

        weight_align = self.hparams.weight_alignment
        weight_pure = self.hparams.weight_pure

        loss_cross_total = loss_cross_img + loss_cross_txt
        loss_self_total = loss_self_img + loss_self_txt
        loss_pure_total = loss_pure_img + self.recon_loss_fn(
            self.model.decode_text_vec(torch.cat([out['z_sem_txt'], torch.zeros_like(out['z_noise_txt'])], dim=-1)),
            real_txt_feats
        )

        total_loss = loss_cross_total + \
                     (self.hparams.lambda_elbo * loss_elbo) + \
                     loss_kl + \
                     (weight_align * loss_align) + \
                     (weight_pure * loss_pure_total)

        val_recon_only = loss_self_total + loss_cross_total

        self.val_img_embeds.append(out['mu_sem_img'].detach().cpu())
        self.val_txt_embeds.append(out['mu_sem_txt'].detach().cpu())

        self.log('val_loss', total_loss, prog_bar=True)
        self.log('val_recon_only', val_recon_only, prog_bar=False)

        return total_loss

    def on_validation_epoch_end(self):
        if not self.val_img_embeds or not self.val_txt_embeds:
            return

        all_img = torch.cat(self.val_img_embeds, dim=0)
        all_txt = torch.cat(self.val_txt_embeds, dim=0)

        all_img = all_img.to(self.device)
        all_txt = all_txt.to(self.device)

        try:
            retrieval_res = compute_retrieval_metrics(all_img, all_txt, k_values=[1, 5, 10])

            sim_res = compute_semantic_similarity(all_img, all_txt)

            self.log('val_R@1', retrieval_res['R@1'], prog_bar=True)

            print("\n=== VALIDATION RESULTS ===")
            print(f"R@1: {retrieval_res['R@1']:.2f}% | R@5: {retrieval_res['R@5']:.2f}% | R@10: {retrieval_res['R@10']:.2f}%")
            print(f"Alignment Score: {sim_res['alignment_score']:.4f}")
            print("==========================\n")

        except Exception as e:
            print(f"Error while computing validation metrics: {e}")

        self.val_img_embeds.clear()
        self.val_txt_embeds.clear()

    def on_test_start(self):
        self.test_img_embeds = []
        self.test_txt_embeds = []
        self.test_img_noise = []
        self.test_txt_noise = []

    def test_step(self, batch, batch_idx):
        real_img_feats, real_txt_feats, _ = batch

        mu_sem_txt, _, mu_noise_txt, _ = self.model.encode_text(real_txt_feats)
        mu_sem_img, _, mu_noise_img, _ = self.model.encode_image(real_img_feats)

        self.test_img_embeds.append(mu_sem_img)
        self.test_txt_embeds.append(mu_sem_txt)

        if len(self.test_img_embeds) < 50:
            self.test_img_noise.append(mu_noise_img)
            self.test_txt_noise.append(mu_noise_txt)

    def on_test_epoch_end(self):
        if len(self.test_img_embeds) == 0:
            return

        all_img = torch.cat(self.test_img_embeds, dim=0)
        all_txt = torch.cat(self.test_txt_embeds, dim=0)

        all_img_noise = torch.cat(self.test_img_noise, dim=0) if self.test_img_noise else None
        all_txt_noise = torch.cat(self.test_txt_noise, dim=0) if self.test_txt_noise else None

        ret_metrics = compute_bidirectional_retrieval(all_img, all_txt, k_values=[1, 5, 10])
        self.log_dict(ret_metrics)

        if self.hparams.dataset.lower() == "coco":
            res_1k = compute_coco_1k_metrics(all_img, all_txt, k_values=[1, 5, 10])
            self.log_dict(res_1k)

        sim_res = compute_semantic_similarity(all_img, all_txt)
        self.log_dict(sim_res)


        print_results(sim_res, ret_metrics, res_1k=res_1k if self.hparams.dataset.lower() == "coco" else None, dataset_name="MS-COCO" if self.hparams.dataset.lower() == "coco" else "Flickr30k")

        n_plot = min(all_img_noise.size(0), all_img.size(0))

        latents_for_pca = {
            "sem_img": all_img[:n_plot].cpu().detach().numpy(),
            "sem_txt": all_txt[:n_plot].cpu().detach().numpy(),
            "noise_img": all_img_noise[:n_plot].cpu().detach().numpy(),
            "noise_txt": all_txt_noise[:n_plot].cpu().detach().numpy(),
        }

        plot_tsne_and_log(latents_for_pca, dim=2, max_points=3000)

        self.test_img_embeds.clear()
        self.test_txt_embeds.clear()
        self.test_img_noise.clear()
        self.test_txt_noise.clear()
