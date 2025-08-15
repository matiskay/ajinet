import os
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset 
import unicodedata


# Sanitize class names by:
# 1. Normalizing to NFD form to decompose accented characters (e.g., "é" → "e" + "́").
# 2. Removing non-spacing marks (Unicode category 'Mn') to strip accents.
# 3. Lowercasing alphanumeric characters and replacing all others with underscores.
#    For example: "Pollo al horno con puré" → "pollo_al_horno_con_pure"
def sanitize_class_name(name: str) -> str:
    """
    Convert a string into a sanitized class name by lowercasing, replacing
    non-alphanumeric characters with underscores, and removing accents.
    """
    result = []
    for c in unicodedata.normalize('NFD', name):  # Decompose characters (e.g., é → e + ́)
        if unicodedata.category(c) != 'Mn':  # Skip non-spacing marks (e.g., accents)
            if c.isalnum():
                result.append(c.lower())  # Lowercase alphanumeric character
            else:
                result.append('_')  # Replace non-alphanumeric with underscore
    return ''.join(result)


class PeruFoodNetDataset(Dataset):
    def __init__(self, root_dir: str, transform=None) -> None:
        """
        Custom dataset for loading PeruFoodNet images.

        Args:
            root_dir (str): Path to the root directory of the dataset.
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.root_dir = Path(root_dir)
        self.transform = transform

        # List all (image_path, label_index) pairs
        self.samples = []
        self.class_to_idx = {}
        self.idx_to_class = {}

        classes = sorted(p.name for p in self.root_dir.iterdir() if p.is_dir())
        for idx, class_name in enumerate(classes):
            class_path = self.root_dir / class_name
            if class_path.is_dir():
                sanitized_class_name = sanitize_class_name(class_name)
                self.class_to_idx[sanitized_class_name] = idx
                self.idx_to_class[idx] = sanitized_class_name
                for fname in os.listdir(class_path):
                    if fname.lower().endswith(('.jpg')):
                        img_path = class_path / fname
                        self.samples.append((img_path, idx))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[Image.Image, int, str]:
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label, str(img_path.name)

    @property
    def image_paths(self):
        return [path for path, _ in self.samples]

    @property
    def labels(self):
        return [label for _, label in self.samples]

    def __repr__(self):
        return f"PeruFoodNetDataset(num_samples={len(self)}, classes={list(self.class_to_idx.keys())})"

if __name__ == "__main__":
    dataset = PeruFoodNetDataset(root_dir="data/perufoodnet")
    print(dataset)