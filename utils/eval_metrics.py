import torch
import torch.nn.functional as F


def compute_csls_sim(txt_emb, img_emb, k=10):
    sims = torch.matmul(txt_emb, img_emb.t())

    mean_sim_txt = sims.topk(k, dim=1)[0].mean(dim=1, keepdim=True)

    mean_sim_img = sims.topk(k, dim=0)[0].mean(dim=0, keepdim=True)

    csls_sims = (2 * sims) - mean_sim_txt - mean_sim_img

    return csls_sims


def compute_coco_1k_metrics(img_emb, txt_emb, k_values=[1, 5, 10]):
    n_folds = 5
    images_per_fold = 1000
    captions_per_image = 5

    rows_per_fold = images_per_fold * captions_per_image

    sum_metrics = {}

    for i in range(n_folds):
        start_idx = i * rows_per_fold
        end_idx = (i + 1) * rows_per_fold

        img_slice = img_emb[start_idx: end_idx]
        txt_slice = txt_emb[start_idx: end_idx]

        fold_res = compute_bidirectional_retrieval(img_slice, txt_slice, k_values)

        for key, val in fold_res.items():
            sum_metrics[key] = sum_metrics.get(key, 0.0) + val

    avg_metrics = {f"1k_{key}": val / n_folds for key, val in sum_metrics.items()}

    return avg_metrics

def compute_bidirectional_retrieval(img_emb, txt_emb, k_values=[1, 5, 10]):
    device = img_emb.device

    txt_emb = F.normalize(txt_emb, p=2, dim=-1)
    img_emb = F.normalize(img_emb, p=2, dim=-1)

    img_unique = img_emb[::5]

    sim_t2i = compute_csls_sim(txt_emb, img_unique)

    num_txt = txt_emb.size(0)
    targets_t2i = torch.arange(num_txt, device=device) // 5
    targets_t2i = targets_t2i.view(-1, 1)

    max_k = max(k_values)
    _, preds_t2i = sim_t2i.topk(max_k, dim=1)

    results = {}

    for k in k_values:
        hits = torch.eq(preds_t2i[:, :k], targets_t2i).any(dim=1)
        results[f't2i_R@{k}'] = hits.float().mean().item() * 100


    _, preds_i2t = sim_t2i.t().topk(max_k, dim=1)

    preds_i2t_img_ids = preds_i2t // 5

    num_img = img_unique.size(0)
    targets_i2t = torch.arange(num_img, device=device).view(-1, 1)

    for k in k_values:
        hits = torch.eq(preds_i2t_img_ids[:, :k], targets_i2t).any(dim=1)
        results[f'i2t_R@{k}'] = hits.float().mean().item() * 100

    for k in k_values:
        results[f'mean_R@{k}'] = (results[f't2i_R@{k}'] + results[f'i2t_R@{k}']) / 2

    results['rsum'] = sum([results[f't2i_R@{k}'] for k in k_values]) + \
                      sum([results[f'i2t_R@{k}'] for k in k_values])

    return results

def compute_retrieval_metrics(img_emb, txt_emb, k_values=[1, 5, 10]):
    device = img_emb.device

    img_gallery = img_emb[::5]

    txt_emb = F.normalize(txt_emb, p=2, dim=-1)
    img_gallery = F.normalize(img_gallery, p=2, dim=-1)

    sim_matrix = compute_csls_sim(txt_emb, img_gallery)

    num_queries = txt_emb.size(0)
    targets = torch.arange(num_queries, device=device) // 5
    targets_expanded = targets.view(-1, 1)

    max_k = max(k_values)
    _, top_k_indices = sim_matrix.topk(max_k, dim=1)

    results = {}
    for k in k_values:
        current_top_k = top_k_indices[:, :k]
        hits = torch.eq(current_top_k, targets_expanded).any(dim=1)
        score = hits.float().mean().item() * 100
        results[f'R@{k}'] = score

    return results


def compute_semantic_similarity(img_emb, txt_emb):
    img_emb = img_emb.float()
    txt_emb = txt_emb.float()

    img_emb = F.normalize(img_emb, p=2, dim=-1, eps=1e-8)
    txt_emb = F.normalize(txt_emb, p=2, dim=-1, eps=1e-8)

    if torch.isnan(img_emb).any() or torch.isinf(img_emb).any():
        print("!!! WARNING: Found NaN/Inf in Image vectors !!!")
        img_emb = torch.nan_to_num(img_emb, nan=0.0, posinf=1.0, neginf=-1.0)

    if torch.isnan(txt_emb).any() or torch.isinf(txt_emb).any():
        print("!!! WARNING: Found NaN/Inf in Text vectors !!!")
        txt_emb = torch.nan_to_num(txt_emb, nan=0.0, posinf=1.0, neginf=-1.0)

    pos_sim = (img_emb * txt_emb).sum(dim=1).mean().item()

    sim_matrix = torch.matmul(img_emb, txt_emb.t())

    n = sim_matrix.size(0)
    sum_all = sim_matrix.sum()
    sum_diag = torch.trace(sim_matrix)
    neg_sim = (sum_all - sum_diag) / (n * (n - 1))

    neg_sim_val = neg_sim.item()
    if not torch.isfinite(torch.tensor(neg_sim_val)):
        neg_sim_val = 0.0

    return {
        'sim_pos': pos_sim,
        'sim_neg': neg_sim_val,
        'alignment_score': pos_sim - neg_sim_val
    }


def compute_zero_shot_proxy(img_emb, txt_emb, k=5):
    img_emb = F.normalize(img_emb, p=2, dim=-1)
    txt_emb = F.normalize(txt_emb, p=2, dim=-1)

    batch_size = img_emb.size(0)
    correct = 0

    sims = torch.matmul(img_emb, txt_emb.t())

    diag_mask = torch.eye(batch_size, device=img_emb.device).bool()

    for i in range(batch_size):
        target_score = sims[i, i]

        other_scores = sims[i, ~diag_mask[i]]

        if len(other_scores) >= k - 1:
            perm = torch.randperm(len(other_scores))
            distractors = other_scores[perm[:k - 1]]

            if target_score > distractors.max():
                correct += 1
        else:
            correct += 1

    return {'zero_shot_acc': (correct / batch_size) * 100}