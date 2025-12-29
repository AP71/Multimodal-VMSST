import os
import json
from PIL import Image
from torch.utils.data import Dataset

class CocoKarpathyDataset(Dataset):
    def __init__(self, root_dir, json_path, split='train', transform=None):
        self.root_dir = root_dir
        self.transform = transform

        print(f"Loading split '{split}' from {json_path}...")
        with open(json_path, 'r') as f:
            data = json.load(f)

        self.images = data['images']

        if split == 'train':
            self.data = [x for x in self.images if x['split'] in ['train', 'restval']]
        else:
            self.data = [x for x in self.images if x['split'] == split]

        print(f"-> {len(self.data)} images found for split '{split}'.")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        entry = self.data[idx]

        filename = entry['filename']
        img_id = entry['imgid']

        path_train = os.path.join(self.root_dir, 'train2014', filename)
        path_val = os.path.join(self.root_dir, 'val2014', filename)

        if os.path.exists(path_train):
            img_path = path_train
        elif os.path.exists(path_val):
            img_path = path_val
        else:
            raise FileNotFoundError(f"Image not found: {filename}")

        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            image = Image.new('RGB', (224, 224))

        if self.transform:
            image = self.transform(image)

        captions = [s['raw'] for s in entry['sentences']]

        return {
            'image': image,
            'captions': captions,
            'img_id': img_id
        }