import torch
import torch.nn as nn

class ResidualBlock(nn.Module):
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim)
        )
        self.activation = nn.GELU()

    def forward(self, x):
        return self.activation(x + self.block(x))


class DeepProjectionHead(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=1024, num_blocks=2, dropout=0.1):
        super().__init__()

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        self.blocks = nn.Sequential(*[
            ResidualBlock(hidden_dim, dropout) for _ in range(num_blocks)
        ])

        self.output_proj = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.input_proj(x)
        x = self.blocks(x)
        x = self.output_proj(x)
        return x

class MultimodalVMSST(nn.Module):
    def __init__(self, input_dim=1024, latent_dim=512, encoder_hidden_dim=1024, decoder_hidden_dim=2048, dropout=0.1):
        super().__init__()

        self.latent_dim = latent_dim

        # Text branch
        self.txt_sem_mu = DeepProjectionHead(input_dim, latent_dim, encoder_hidden_dim, num_blocks=2, dropout=dropout)
        self.txt_sem_logvar = DeepProjectionHead(input_dim, latent_dim, encoder_hidden_dim, num_blocks=2, dropout=dropout)
        self.txt_noise_mu = DeepProjectionHead(input_dim, latent_dim, encoder_hidden_dim, num_blocks=1, dropout=dropout)
        self.txt_noise_logvar = DeepProjectionHead(input_dim, latent_dim, encoder_hidden_dim, num_blocks=1, dropout=dropout)

        # Image branch
        self.img_sem_mu = DeepProjectionHead(input_dim, latent_dim, encoder_hidden_dim, num_blocks=2, dropout=dropout)
        self.img_sem_logvar = DeepProjectionHead(input_dim, latent_dim, encoder_hidden_dim, num_blocks=2, dropout=dropout)
        self.img_noise_mu = DeepProjectionHead(input_dim, latent_dim, encoder_hidden_dim, num_blocks=1, dropout=dropout)
        self.img_noise_logvar = DeepProjectionHead(input_dim, latent_dim, encoder_hidden_dim, num_blocks=1, dropout=dropout)

        decoder_input_dim = latent_dim * 2

        self.img_decoder = nn.Sequential(
            nn.Linear(decoder_input_dim, decoder_hidden_dim),
            nn.LayerNorm(decoder_hidden_dim),
            nn.GELU(),

            ResidualBlock(decoder_hidden_dim, dropout=dropout),
            ResidualBlock(decoder_hidden_dim, dropout=dropout),

            nn.Linear(decoder_hidden_dim, 1024),  # Output DINO
        )

        self.text_decoder = nn.Sequential(
            nn.Linear(decoder_input_dim, decoder_hidden_dim),
            nn.LayerNorm(decoder_hidden_dim),
            nn.GELU(),

            ResidualBlock(decoder_hidden_dim, dropout=dropout),
            ResidualBlock(decoder_hidden_dim, dropout=dropout),

            nn.Linear(decoder_hidden_dim, 1024)  # Output RoBERTa
        )

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        else:
            return mu

    def encode_text(self, x):
        return (
            self.txt_sem_mu(x), self.txt_sem_logvar(x),
            self.txt_noise_mu(x), self.txt_noise_logvar(x)
        )

    def encode_image(self, x):
        return (
            self.img_sem_mu(x), self.img_sem_logvar(x),
            self.img_noise_mu(x), self.img_noise_logvar(x)
        )

    def decode_image_vec(self, z):
        return self.img_decoder(z)

    def decode_text_vec(self, z):
        return self.text_decoder(z)

    def forward(self, img_feats, txt_feats):
        mu_sem_t, lv_sem_t, mu_noi_t, lv_noi_t = self.encode_text(txt_feats)
        mu_sem_i, lv_sem_i, mu_noi_i, lv_noi_i = self.encode_image(img_feats)

        z_sem_txt = self.reparameterize(mu_sem_t, lv_sem_t)
        z_noise_txt = self.reparameterize(mu_noi_t, lv_noi_t)
        z_sem_img = self.reparameterize(mu_sem_i, lv_sem_i)
        z_noise_img = self.reparameterize(mu_noi_i, lv_noi_i)

        return {
            'z_sem_txt': z_sem_txt, 'z_noise_txt': z_noise_txt,
            'mu_sem_txt': mu_sem_t, 'logvar_sem_txt': lv_sem_t,
            'mu_noise_txt': mu_noi_t, 'logvar_noise_txt': lv_noi_t,

            'z_sem_img': z_sem_img, 'z_noise_img': z_noise_img,
            'mu_sem_img': mu_sem_i, 'logvar_sem_img': lv_sem_i,
            'mu_noise_img': mu_noi_i, 'logvar_noise_img': lv_noi_i,
        }
