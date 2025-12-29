import json
import os

from PIL import Image
from torch.utils.data import Dataset


class FlickrKarpathyDataset(Dataset):
    def __init__(self, root_dir, json_path, split='test', transform=None):
        self.root_dir = root_dir  # Cartella che contiene la sottocartella 'images'
        self.transform = transform

        print(f"Loading Flickr30k split '{split}' from {json_path}...")
        with open(json_path, 'r') as f:
            data = json.load(f)

        self.images = data['images']

        self.data = [x for x in self.images if x['split'] == split]

        print(f"-> {len(self.data)} images found for Flickr '{split}'.")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        entry = self.data[idx]
        filename = entry['filename']
        img_id = entry['imgid']

        img_path = os.path.join(self.root_dir, 'images', filename)

        try:
            image = Image.open(img_path).convert('RGB')
        except FileNotFoundError:
            img_path = os.path.join(self.root_dir, 'flickr30k_images', filename)
            image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        captions = [s['raw'] for s in entry['sentences']]

        return {
            'image': image,
            'captions': captions,
            'img_id': img_id
        }