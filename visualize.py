import pathlib
import typer
import torch
from tqdm import tqdm
from utils.device import get_device
from sklearn.metrics import confusion_matrix as sklearn_confusion_matrix, ConfusionMatrixDisplay
from dataset import PeruFoodNetDataset
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from models.resnet18 import get_model
import logging

from sklearn.manifold import TSNE
import numpy as np
import matplotlib.cm as cm
from matplotlib.patches import Rectangle

from tqdm import tqdm

import matplotlib.pyplot as plt
import seaborn as sns

# For convex hull and image thumbnail annotation in t-SNE plot
from PIL import Image
from matplotlib.offsetbox import OffsetImage, AnnotationBbox

import time
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay


import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms
from torch.utils.data import DataLoader, random_split
from dataset import PeruFoodNetDataset
from torch.utils.tensorboard import SummaryWriter

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


app = typer.Typer()


@app.command()
def confusion_matrix(
    model_path: pathlib.Path = typer.Option(..., help="Path to the model to visualize."),
):
    """
    Visualize the model.
    """
    device = get_device()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])
    dataset = PeruFoodNetDataset("data/perufoodnet", transform=transform)

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    # Ensure reproducible random split of the dataset
    generator = torch.Generator().manual_seed(42)
    _, val_dataset = random_split(dataset, [train_size, val_size], generator=generator)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    model = get_model(num_classes=len(dataset.class_to_idx)).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    typer.echo(f"Model loaded from {model_path}.")

    val_labels = []
    val_preds = []
    model.eval()
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Validation"):
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            val_preds.extend(predicted.cpu().numpy())
            val_labels.extend(labels.cpu().numpy())

    if not pathlib.Path(model_path).exists():
        typer.echo(f"Model file {model_path} does not exist.")
        raise typer.Exit(1)

    cm = sklearn_confusion_matrix(val_labels, val_preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=list(dataset.class_to_idx.keys()))
    fig, ax = plt.subplots(figsize=(10, 10))
    disp.plot(ax=ax, cmap='Blues', colorbar=True)
    ax.set_xticklabels(disp.display_labels, rotation='vertical')
    ax.set_yticklabels(disp.display_labels, rotation='horizontal')
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png")
    logging.info("Saved confusion matrix to confusion_matrix.png")
    plt.close()


@app.command()
def t_sne(
    model_path: pathlib.Path = typer.Option(..., help="Path to the model to visualize."),
):
    """
    Visualize the model.
    """
    device = get_device()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])
    dataset = PeruFoodNetDataset("data/perufoodnet", transform=transform)

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    # Ensure reproducible random split of the dataset
    generator = torch.Generator().manual_seed(42)
    _, val_dataset = random_split(dataset, [train_size, val_size], generator=generator)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    model = get_model(num_classes=len(dataset.class_to_idx)).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    typer.echo(f"Model loaded from {model_path}.")

    features = []
    labels_list = []
    model.eval()
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Validation"):
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            features.extend(outputs.cpu().numpy())
            labels_list.extend(labels.cpu().numpy())

    if not pathlib.Path(model_path).exists():
        typer.echo(f"Model file {model_path} does not exist.")
        raise typer.Exit(1)

    tsne = TSNE(n_components=2, perplexity=30, random_state=42)
    reduced = tsne.fit_transform(np.array(features))

    x_min, x_max = reduced.min(0), reduced.max(0)
    reduced_norm = (reduced - x_min) / (x_max - x_min)

    num_classes = len(dataset.class_to_idx)
    class_colors = sns.color_palette("husl", n_colors=num_classes)
    idx_to_class = {v: k for k, v in dataset.class_to_idx.items()}

    plt.style.use('ggplot')
    colors = sns.color_palette("husl", n_colors=num_classes)
    fig, ax = plt.subplots(figsize=(12, 10))
    class_colors = colors
    for label_idx in range(num_classes):
        indices = [i for i, lbl in enumerate(labels_list) if lbl == label_idx]
        points = reduced_norm[indices]
        rgb_color = class_colors[label_idx]
        # Scatter points for this class
        ax.scatter(points[:, 0], points[:, 1], color=rgb_color, label=idx_to_class[label_idx], s=10)
        # Convex hull visualization for class cluster (removed)
        # Add a single thumbnail image per class at the centroid
        if len(indices) > 0:
            representative_idx = indices[0]
            image_path = dataset.image_paths[val_dataset.indices[representative_idx]]
            try:
                img = Image.open(image_path).resize((32, 32))
                imagebox = OffsetImage(img, zoom=1.0)
                ab = AnnotationBbox(imagebox, points.mean(axis=0), frameon=False, box_alignment=(0.5, 0.5))
                ax.add_artist(ab)

                # Draw external rectangle around the thumbnail
                centroid_x, centroid_y = points.mean(axis=0)
                rect = Rectangle(
                    (centroid_x - 0.03, centroid_y - 0.03),
                    0.06, 0.06,
                    linewidth=2,
                    edgecolor=rgb_color,
                    facecolor='none',
                    zorder=3
                )
                ax.add_patch(rect)

                # Add class name label under the image
                ax.text(
                    centroid_x, centroid_y - 0.045,
                    idx_to_class[label_idx],
                    fontsize=7, ha='center', va='top',
                    bbox=dict(facecolor='white', alpha=0.6, edgecolor='none', boxstyle='round,pad=0.2')
                )
            except Exception as e:
                logging.warning(f"Failed to load image for class {idx_to_class[label_idx]}: {e}")

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("t-SNE Scatterplot of Validation Set Features", fontsize=14)
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize='small', title="Classes", frameon=False)

    plt.tight_layout()
    plt.savefig("tsne_scatterplot.png", dpi=300, bbox_inches='tight')
    plt.close()
    logging.info("Saved t-SNE scatterplot to tsne_scatterplot.png")

if __name__ == "__main__":
    app()