import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

def plot_tsne_and_log(latents, dim=2, max_points=3000):
    if len(latents["sem_img"]) == 0: return

    print(f"⏳ Starting t-SNE ({dim}D)... This may require some time...")

    sem_img = latents["sem_img"]
    sem_txt = latents["sem_txt"]
    noi_img = latents["noise_img"]
    noi_txt = latents["noise_txt"]

    if max_points is not None and sem_img.shape[0] > max_points:
        print(f"   -> Subsampling to {max_points} points.")
        indices = np.random.choice(sem_img.shape[0], max_points, replace=False)
        sem_img = sem_img[indices]
        sem_txt = sem_txt[indices]
        noi_img = noi_img[indices]
        noi_txt = noi_txt[indices]

    all_data = np.concatenate([sem_img, sem_txt, noi_img, noi_txt], axis=0)
    n = sem_img.shape[0]

    tsne = TSNE(n_components=dim, perplexity=30, init='pca', learning_rate='auto', random_state=42)
    tsne_result = tsne.fit_transform(all_data)

    p_sem_img = tsne_result[0:n]
    p_sem_txt = tsne_result[n:2 * n]
    p_noi_img = tsne_result[2 * n:3 * n]
    p_noi_txt = tsne_result[3 * n:4 * n]

    fig = plt.figure(figsize=(12, 10))
    alpha_noise, s_noise = 0.6, 20
    alpha_sem, s_sem = 0.6, 20

    if dim == 2:
        ax = fig.add_subplot(111)

        ax.scatter(p_noi_img[:, 0], p_noi_img[:, 1], c='green', label='Image Noise', alpha=alpha_noise, s=s_noise)
        ax.scatter(p_noi_txt[:, 0], p_noi_txt[:, 1], c='orange', label='Text Noise', alpha=alpha_noise, s=s_noise)

        ax.scatter(p_sem_img[:, 0], p_sem_img[:, 1], c='red', label='Image Semantic', alpha=alpha_sem, s=s_sem)
        ax.scatter(p_sem_txt[:, 0], p_sem_txt[:, 1], c='blue', label='Text Semantic', alpha=alpha_sem, s=s_sem)

        ax.set_xlabel("t-SNE Dim 1")
        ax.set_ylabel("t-SNE Dim 2")

    elif dim == 3:
        ax = fig.add_subplot(111, projection='3d')

        ax.scatter(p_noi_img[:, 0], p_noi_img[:, 1], p_noi_img[:, 2], c='green', label='Image Noise',
                   alpha=alpha_noise, s=s_noise)
        ax.scatter(p_noi_txt[:, 0], p_noi_txt[:, 1], p_noi_txt[:, 2], c='orange', label='Text Noise', alpha=alpha_noise,
                   s=s_noise)

        ax.scatter(p_sem_img[:, 0], p_sem_img[:, 1], p_sem_img[:, 2], c='red', label='Image Semantic', alpha=alpha_sem,
                   s=s_sem)
        ax.scatter(p_sem_txt[:, 0], p_sem_txt[:, 1], p_sem_txt[:, 2], c='blue', label='Text Semantic', alpha=alpha_sem,
                   s=s_sem)

        ax.set_xlabel("t-SNE Dim 1")
        ax.set_ylabel("t-SNE Dim 2")
        ax.set_zlabel("t-SNE Dim 3")

        ax.view_init(elev=20, azim=45)

    plt.title(f"Latent Space t-SNE ({dim}D)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    filename = f"latent_space_tsne_{dim}d.png"
    plt.savefig(filename, dpi=300)

    plt.close(fig)
    print(f"✅ Graph saved as '{filename}'")

def plot_tsne_and_log_CLIP(latents, dim=2, max_points=3000):
    if len(latents["sem_img"]) == 0: return

    print(f"⏳ Starting t-SNE ({dim}D)... This may take some time...")

    sem_img = latents["sem_img"]
    sem_txt = latents["sem_txt"]

    if max_points is not None and sem_img.shape[0] > max_points:
        print(f"   -> Subsampling to {max_points} points.")
        indices = np.random.choice(sem_img.shape[0], max_points, replace=False)
        sem_img = sem_img[indices]
        sem_txt = sem_txt[indices]

    all_data = np.concatenate([sem_img, sem_txt], axis=0)
    n = sem_img.shape[0]

    tsne = TSNE(n_components=dim, perplexity=30, init='pca', learning_rate='auto', random_state=42)
    tsne_result = tsne.fit_transform(all_data)

    p_sem_img = tsne_result[0:n]
    p_sem_txt = tsne_result[n:2 * n]

    fig = plt.figure(figsize=(12, 10))
    alpha_noise, s_noise = 0.6, 20
    alpha_sem, s_sem = 0.6, 20

    if dim == 2:
        ax = fig.add_subplot(111)

        ax.scatter(p_sem_img[:, 0], p_sem_img[:, 1], c='red', label='IMAGE', alpha=alpha_sem, s=s_sem)
        ax.scatter(p_sem_txt[:, 0], p_sem_txt[:, 1], c='blue', label='TEXT', alpha=alpha_sem, s=s_sem)

        ax.set_xlabel("t-SNE Dim 1")
        ax.set_ylabel("t-SNE Dim 2")

    elif dim == 3:
        ax = fig.add_subplot(111, projection='3d')

        ax.scatter(p_sem_img[:, 0], p_sem_img[:, 1], p_sem_img[:, 2], c='red', label='IMAGE', alpha=alpha_sem,
                   s=s_sem)
        ax.scatter(p_sem_txt[:, 0], p_sem_txt[:, 1], p_sem_txt[:, 2], c='blue', label='TEXT', alpha=alpha_sem,
                   s=s_sem)

        ax.set_xlabel("t-SNE Dim 1")
        ax.set_ylabel("t-SNE Dim 2")
        ax.set_zlabel("t-SNE Dim 3")

        ax.view_init(elev=20, azim=45)

    plt.title(f"Latent Space t-SNE ({dim}D)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    filename = f"latent_space_tsne_{dim}d_clip.png"
    plt.savefig(filename, dpi=300)  # Alta risoluzione

    plt.close(fig)
    print(f"✅ Graph saved as '{filename}'")