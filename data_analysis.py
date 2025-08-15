import matplotlib.pyplot as plt
from collections import Counter, defaultdict
from PIL import Image
from pathlib import Path
import pandas as pd
import random

from dataset import PeruFoodNetDataset

# Load dataset
dataset = PeruFoodNetDataset(root_dir="data/perufoodnet")

# --- Summary ---
print(f"Total samples: {len(dataset)}")
print(f"Number of classes: {len(dataset.class_to_idx)}")
print("Classes:", list(dataset.class_to_idx.keys()))

# --- Class distribution ---
label_counts = Counter(label for _, label in dataset.samples)
class_counts = {dataset.idx_to_class[idx]: count for idx, count in label_counts.items()}

plt.figure(figsize=(10, 5))
plt.bar(class_counts.keys(), class_counts.values())
plt.xticks(rotation=45, ha='right')
plt.title("Image Count per Class")
plt.xlabel("Class")
plt.ylabel("Count")
plt.tight_layout()
plt.show()


def show_samples_per_class(dataset, samples_per_class=3):
    class_names = list(dataset.class_to_idx.keys())
    num_classes = len(class_names)
    _, axes = plt.subplots(
        num_classes, samples_per_class,
        figsize=(samples_per_class * 2.5, num_classes * 2.5)
    )

    # Collect all samples per class, then randomly sample up to samples_per_class images per class
    all_class_samples = defaultdict(list)
    for path, label in dataset.samples:
        class_name = dataset.idx_to_class[label]
        all_class_samples[class_name].append(path)

    class_to_images = {
        class_name: random.sample(paths, min(samples_per_class, len(paths)))
        for class_name, paths in all_class_samples.items()
    }

    for row_idx, class_name in enumerate(class_names):
        for col_idx in range(samples_per_class):
            ax = axes[row_idx, col_idx] if num_classes > 1 else axes[col_idx]
            if col_idx < len(class_to_images[class_name]):
                img = Image.open(class_to_images[class_name][col_idx])
                # Resize to square thumbnail
                img = img.resize((128, 128), Image.Resampling.LANCZOS)
                ax.imshow(img)
                if col_idx == 0:
                    ax.set_title(class_name, fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])

    plt.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01, wspace=0.1, hspace=0.1)
    # plt.show()
    plt.savefig("samples_per_class.png")


show_samples_per_class(dataset, samples_per_class=10)

# --- Image size distribution ---
sizes = defaultdict(int)
for img_path, _ in dataset.samples:
    with Image.open(img_path) as img:
        sizes[img.size] += 1

top_sizes = dict(sorted(sizes.items(), key=lambda x: x[1], reverse=True)[:10])
plt.bar([str(k) for k in top_sizes.keys()], top_sizes.values())
plt.xticks(rotation=45, ha='right')
plt.title("Top Image Sizes")
plt.xlabel("Size (width, height)")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# --- Optional: tabular summary ---
df = pd.DataFrame(dataset.samples, columns=["filepath", "label_idx"])
df["class_name"] = df["label_idx"].map(dataset.idx_to_class)
print(df.head())