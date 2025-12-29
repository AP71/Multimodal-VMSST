import random
import torch
import os
from torch.utils.data import DataLoader
from torchvision import transforms
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm

from CocoKarpathyDataset import CocoKarpathyDataset
from dataset.FlickrKarpathyDataset import FlickrKarpathyDataset

BATCH_SIZE = 32
NUM_WORKERS = 0
OUTPUT_DIR = r"B:\Dataset\Flickr30k\processed_data"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


COCO_ROOT = r"B:\Dataset\Flickr30k"
JSON_PATH = os.path.join(COCO_ROOT, "dataset_flickr30k.json")


def custom_collate_fn(batch):
    images = torch.stack([item['image'] for item in batch])
    captions = [item['captions'] for item in batch]
    return {'image': images, 'captions': captions}

def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0]
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

def main(split='train'):
    torch.set_grad_enabled(False)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Device: {DEVICE}")


    print("1. Loading Models...")
    dino = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14').to(DEVICE)
    dino.eval()

    tokenizer = AutoTokenizer.from_pretrained('sentence-transformers/roberta-large-nli-stsb-mean-tokens')
    roberta = AutoModel.from_pretrained('sentence-transformers/roberta-large-nli-stsb-mean-tokens').to(DEVICE)
    roberta.eval()


    dino_transform = transforms.Compose([
        transforms.Resize((518, 518)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    dataset = FlickrKarpathyDataset(root_dir=COCO_ROOT, json_path=JSON_PATH, split=split, transform=dino_transform)

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=custom_collate_fn,
        pin_memory=True,
    )

    print(f"3. Starting extraction on {len(dataset)} images...")
    all_img_feats = []
    all_txt_feats = []
    all_token_ids = []

    for batch in tqdm(dataloader):
        images = batch['image'].to(DEVICE, non_blocking=True)

        img_outputs = dino(images)

        captions_list_of_lists = batch['captions']
        flat_captions = []
        repeated_img_feats = []

        for i in range(len(images)):
            curr_captions = captions_list_of_lists[i]
            target_count = 5
            if len(curr_captions) > target_count:
                curr_captions = curr_captions[:target_count]
            elif len(curr_captions) < target_count:
                while len(curr_captions) < target_count:
                    curr_captions.append(random.choice(curr_captions))

            flat_captions.extend(curr_captions)
            repeated_img_feats.append(img_outputs[i].cpu().repeat(target_count, 1))

        text_batch_size = 64

        for k in range(0, len(flat_captions), text_batch_size):
            chunk_caps = flat_captions[k: k + text_batch_size]

            encoded = tokenizer(
                chunk_caps,
                padding='max_length',
                truncation=True,
                max_length=64,
                return_tensors='pt'
            ).to(DEVICE)

            txt_out = roberta(**encoded)
            feat_txt_chunk = mean_pooling(txt_out, encoded['attention_mask'])
            token_ids_chunk = encoded['input_ids']

            all_txt_feats.append(feat_txt_chunk.cpu())
            all_token_ids.append(token_ids_chunk.cpu())

        all_img_feats.append(torch.cat(repeated_img_feats))

    print("4. Concatenating and saving features...")
    torch.save(torch.cat(all_img_feats), os.path.join(OUTPUT_DIR, f'{split}_imgs.pt'))
    torch.save(torch.cat(all_txt_feats), os.path.join(OUTPUT_DIR, f'{split}_txts.pt'))
    torch.save(torch.cat(all_token_ids), os.path.join(OUTPUT_DIR, f'{split}_tokens.pt'))
    print("Done!")


if __name__ == "__main__":
    print(f"Versione Torch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    main('train')
    main('val')
    main('test')