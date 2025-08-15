import os
import logging
import time
from dataclasses import dataclass
from enum import Enum

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, Dataset
from torch.utils.tensorboard import SummaryWriter
from torchvision import models, transforms
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.manifold import TSNE
import pandas as pd

# For convex hull and image thumbnail annotation in t-SNE plot
from PIL import Image
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from matplotlib.patches import Rectangle

import typer

from utils.device import get_device
from dataset import PeruFoodNetDataset

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)

app = typer.Typer()


class ModelType(Enum):
    """Enum for different model types."""
    RESNET18 = "resnet18"
    VIT_B_16 = "vit_b_16"


def get_model(model_type: ModelType, num_classes: int):
    """Get a model with custom final layer based on model type."""
    if model_type == ModelType.RESNET18:
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    elif model_type == ModelType.VIT_B_16:
        model = models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT)
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
        return model
    else:
        raise ValueError(f"Unsupported model type: {model_type}")


@dataclass
class ModelConfig:
    """Configuration class for model training."""
    model_type: ModelType = ModelType.RESNET18
    learning_rate: float = 1e-4
    num_epochs: int = 10
    use_augmentation: bool = False
    batch_size: int = 32
    image_size: int = 224

    def __post_init__(self):
        """Initialize derived attributes after dataclass creation."""
        suffix = "_augmented" if self.use_augmentation else ""
        self.model_name = self.model_type.value
        self.model_path = f"trained_models/{self.model_name}{suffix}.pth"
        self.log_dir = f"runs/{self.model_name}{suffix}"


def get_transforms(use_augmentation=False):
    """Get image transforms based on augmentation setting."""
    if use_augmentation:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.1
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ])


def get_model_info(model, config):
    """Get detailed model architecture information."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # Get architecture-specific information
    if config.model_type == ModelType.RESNET18:
        architecture_info = {
            "Architecture": "ResNet18",
            "Pre-trained Weights": "ImageNet",
            "Final Layer": "Custom Linear Layer"
        }
    elif config.model_type == ModelType.VIT_B_16:
        architecture_info = {
            "Architecture": "Vision Transformer (ViT-B/16)",
            "Pre-trained Weights": "ImageNet",
            "Final Layer": "Custom Linear Layer",
            "Patch Size": "16x16",
            "Embedding Dimension": "768",
            "Number of Heads": "12",
            "Number of Layers": "12"
        }
    
    model_info = {
        "Model Name": config.model_name,
        "Total Parameters": f"{total_params:,}",
        "Trainable Parameters": f"{trainable_params:,}",
        "Non-trainable Parameters": f"{total_params - trainable_params:,}",
        "Input Size": f"{config.image_size}x{config.image_size}x3",
        "Output Size": "num_classes",
        **architecture_info
    }
    
    return model_info


def get_training_info(config, train_size, val_size, device):
    """Get detailed training configuration information."""
    training_info = {
        "Model Type": config.model_type.value,
        "Learning Rate": config.learning_rate,
        "Number of Epochs": config.num_epochs,
        "Batch Size": config.batch_size,
        "Data Augmentation": config.use_augmentation,
        "Training Samples": train_size,
        "Validation Samples": val_size,
        "Device": str(device),
        "Optimizer": "Adam",
        "Loss Function": "CrossEntropyLoss",
        "Model Path": config.model_path,
        "Log Directory": config.log_dir
    }
    
    return training_info


def analyze_class_performance(val_labels, val_preds, class_names):
    """Analyze performance for each class and return top 3 best/worst."""
    # Calculate per-class metrics
    cm = confusion_matrix(val_labels, val_preds)
    class_precision = precision_score(val_labels, val_preds, average=None, zero_division=0)
    class_recall = recall_score(val_labels, val_preds, average=None, zero_division=0)
    class_f1 = f1_score(val_labels, val_preds, average=None, zero_division=0)
    
    # Calculate accuracy per class
    class_accuracy = []
    for i in range(len(class_names)):
        if cm[i].sum() > 0:
            acc = cm[i, i] / cm[i].sum()
        else:
            acc = 0.0
        class_accuracy.append(acc)
    
    # Create performance dataframe
    performance_data = []
    for i, class_name in enumerate(class_names):
        performance_data.append({
            'Class': class_name,
            'Accuracy': class_accuracy[i],
            'Precision': class_precision[i],
            'Recall': class_recall[i],
            'F1-Score': class_f1[i],
            'Support': cm[i].sum()
        })
    
    df = pd.DataFrame(performance_data)
    
    # Sort by F1-score to get best and worst performers
    df_sorted = df.sort_values('F1-Score', ascending=False)
    
    top_3_best = df_sorted.head(3)
    top_3_worst = df_sorted.tail(3)
    
    return df, top_3_best, top_3_worst, cm


def print_model_info(model_info):
    """Print model architecture information in a formatted table."""
    print("\n" + "="*60)
    print("MODEL ARCHITECTURE INFORMATION")
    print("="*60)
    
    max_key_len = max(len(key) for key in model_info.keys())
    for key, value in model_info.items():
        print(f"{key:<{max_key_len}} : {value}")


def print_training_info(training_info):
    """Print training configuration information in a formatted table."""
    print("\n" + "="*60)
    print("TRAINING CONFIGURATION")
    print("="*60)
    
    max_key_len = max(len(key) for key in training_info.keys())
    for key, value in training_info.items():
        print(f"{key:<{max_key_len}} : {value}")


def print_class_performance_table(df, title="CLASS PERFORMANCE SUMMARY"):
    """Print class performance in a formatted table."""
    print(f"\n{title}")
    print("="*80)
    
    # Format the dataframe for display
    display_df = df.copy()
    display_df['Accuracy'] = display_df['Accuracy'].apply(lambda x: f"{x:.3f}")
    display_df['Precision'] = display_df['Precision'].apply(lambda x: f"{x:.3f}")
    display_df['Recall'] = display_df['Recall'].apply(lambda x: f"{x:.3f}")
    display_df['F1-Score'] = display_df['F1-Score'].apply(lambda x: f"{x:.3f}")
    
    print(display_df.to_string(index=False, justify='center'))


def print_top_performers(top_3_best, top_3_worst):
    """Print top 3 best and worst performing classes."""
    print("\n" + "="*80)
    print("TOP 3 BEST PERFORMING CLASSES")
    print("="*80)
    print(top_3_best.to_string(index=False, justify='center'))
    
    print("\n" + "="*80)
    print("TOP 3 WORST PERFORMING CLASSES")
    print("="*80)
    print(top_3_worst.to_string(index=False, justify='center'))


def save_detailed_report(model_info, training_info, df, top_3_best, top_3_worst, 
                        summary_data, filename="detailed_training_report.txt"):
    """Save a comprehensive training report to file."""
    with open(filename, 'w') as f:
        f.write("DETAILED TRAINING REPORT\n")
        f.write("="*80 + "\n\n")
        
        # Model Information
        f.write("MODEL ARCHITECTURE INFORMATION\n")
        f.write("-"*40 + "\n")
        for key, value in model_info.items():
            f.write(f"{key}: {value}\n")
        
        f.write("\nTRAINING CONFIGURATION\n")
        f.write("-"*40 + "\n")
        for key, value in training_info.items():
            f.write(f"{key}: {value}\n")
        
        f.write("\nTRAINING SUMMARY\n")
        f.write("-"*40 + "\n")
        for key, value in summary_data:
            f.write(f"{key}: {value}\n")
        
        f.write("\nCLASS PERFORMANCE SUMMARY\n")
        f.write("-"*40 + "\n")
        f.write(df.to_string(index=False))
        
        f.write("\n\nTOP 3 BEST PERFORMING CLASSES\n")
        f.write("-"*40 + "\n")
        f.write(top_3_best.to_string(index=False))
        
        f.write("\n\nTOP 3 WORST PERFORMING CLASSES\n")
        f.write("-"*40 + "\n")
        f.write(top_3_worst.to_string(index=False))
    
    logging.info(f"Detailed report saved to {filename}")


def train_model(model, train_loader, device, config, writer):
    """Train the model for specified number of epochs."""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)

    logging.info(f"Training with model: {config.model_type.value}")
    logging.info(f"Data Augmentation Enabled: {config.use_augmentation}")
    
    start_time = time.time()
    epoch_losses = []
    correct = 0
    total = 0
    precision = 0
    recall = 0
    f1 = 0
    
    for epoch in range(config.num_epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []

        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            # Handle both (images, labels) and (images, labels, filenames) formats
            if len(batch) == 3:
                images, labels, _ = batch  # Ignore filenames during training
            else:
                images, labels = batch
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        epoch_losses.append(total_loss / len(train_loader))

        precision = precision_score(
            all_labels, all_preds, average='weighted', zero_division=0
        )
        recall = recall_score(
            all_labels, all_preds, average='weighted', zero_division=0
        )
        f1 = f1_score(
            all_labels, all_preds, average='weighted', zero_division=0
        )

        writer.add_scalar("Loss/train", total_loss / len(train_loader), epoch)
        writer.add_scalar("Accuracy/train", 100 * correct / total, epoch)
        writer.add_scalar("Precision/train", precision, epoch)
        writer.add_scalar("Recall/train", recall, epoch)
        writer.add_scalar("F1/train", f1, epoch)

        logging.info(
            f"Epoch {epoch+1} - Loss: {total_loss / len(train_loader):.4f} - "
            f"Accuracy: {100 * correct / total:.2f}%"
        )
        logging.info(
            f"Precision: {precision:.4f} - Recall: {recall:.4f} - "
            f"F1 Score: {f1:.4f}"
        )

    end_time = time.time()
    logging.info(f"Total training time: {(end_time - start_time):.2f} seconds")

    torch.save(model.state_dict(), config.model_path)
    logging.info(f"Saved trained model to {config.model_path}")
    
    return epoch_losses, correct, total, precision, recall, f1, start_time, end_time


def validate_model(model, val_loader, device, class_names):
    """Validate the trained model and return detailed metrics."""
    model.eval()
    val_correct = 0
    val_total = 0
    val_preds = []
    val_labels = []
    image_filenames = []

    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Validation"):
            # Support both (images, labels) and (images, labels, filenames)
            if len(batch) == 3:
                images, labels, filenames = batch
            else:
                images, labels = batch
                filenames = [None] * len(labels)
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()
            val_preds.extend(predicted.cpu().numpy())
            val_labels.extend(labels.cpu().numpy())
            image_filenames.extend(filenames)

    # Validation metrics for multi-class classification using weighted averaging
    val_precision = precision_score(
        val_labels, val_preds, average='weighted', zero_division=0
    )
    val_recall = recall_score(
        val_labels, val_preds, average='weighted', zero_division=0
    )
    val_f1 = f1_score(
        val_labels, val_preds, average='weighted', zero_division=0
    )

    logging.info(f"Validation - Accuracy: {100 * val_correct / val_total:.2f}%")
    logging.info(
        f"Validation - Precision: {val_precision:.4f} - "
        f"Recall: {val_recall:.4f} - F1 Score: {val_f1:.4f}"
    )

    # Get list of misclassified image filenames
    misclassified_images = []
    for i, (true, pred) in enumerate(zip(val_labels, val_preds)):
        if true != pred:
            filename = image_filenames[i]
            true_class = class_names[true]
            pred_class = class_names[pred]
            misclassified_images.append({
                "Filename": filename,
                "True Class": true_class,
                "Predicted Class": pred_class
            })

    # Save to CSV
    misclassified_df = pd.DataFrame(misclassified_images)
    misclassified_df.to_csv("misclassified_images.csv", index=False)
    logging.info("Saved misclassified images to misclassified_images.csv")

    return val_correct, val_total, val_precision, val_recall, val_f1, val_preds, val_labels


def plot_loss_curve(epoch_losses):
    """Plot and save the training loss curve."""
    plt.figure()
    plt.plot(range(1, len(epoch_losses) + 1), epoch_losses, marker='o')
    plt.title("Training Loss per Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.savefig("loss_curve.png")
    logging.info("Saved training loss curve to loss_curve.png")
    plt.close()


def create_tsne_visualization(model, val_loader, device, dataset, val_dataset, class_names):
    """Create t-SNE visualization of the validation set features."""
    logging.info("Creating t-SNE visualization...")
    
    features = []
    labels_list = []
    model.eval()
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Extracting features for t-SNE"):
            # Handle both (images, labels) and (images, labels, filenames) formats
            if len(batch) == 3:
                images, labels, _ = batch  # Ignore filenames for t-SNE
            else:
                images, labels = batch
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            features.extend(outputs.cpu().numpy())
            labels_list.extend(labels.cpu().numpy())

    # Apply t-SNE dimensionality reduction
    tsne = TSNE(n_components=2, perplexity=30, random_state=42)
    reduced = tsne.fit_transform(np.array(features))

    # Normalize the reduced features
    x_min, x_max = reduced.min(0), reduced.max(0)
    reduced_norm = (reduced - x_min) / (x_max - x_min)

    num_classes = len(class_names)
    class_colors = sns.color_palette("husl", n_colors=num_classes)
    idx_to_class = {i: class_name for i, class_name in enumerate(class_names)}

    # Create the visualization
    plt.style.use('ggplot')
    fig, ax = plt.subplots(figsize=(12, 10))
    
    for label_idx in range(num_classes):
        indices = [i for i, lbl in enumerate(labels_list) if lbl == label_idx]
        if len(indices) == 0:
            continue
            
        points = reduced_norm[indices]
        rgb_color = class_colors[label_idx]
        
        # Scatter points for this class
        ax.scatter(points[:, 0], points[:, 1], color=rgb_color, 
                  label=idx_to_class[label_idx], s=10)
        
        # Add a single thumbnail image per class at the centroid
        representative_idx = indices[0]
        # Get the original dataset index from the validation subset
        original_idx = val_dataset.indices[representative_idx]
        image_path = dataset.image_paths[original_idx]
        
        try:
            img = Image.open(image_path).resize((32, 32))
            imagebox = OffsetImage(img, zoom=1.0)
            ab = AnnotationBbox(imagebox, points.mean(axis=0), 
                              frameon=False, box_alignment=(0.5, 0.5))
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
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), 
             fontsize='small', title="Classes", frameon=False)

    plt.tight_layout()
    plt.savefig("tsne_scatterplot.png", dpi=300, bbox_inches='tight')
    plt.close()
    logging.info("Saved t-SNE scatterplot to tsne_scatterplot.png")


def print_training_summary(summary_data):
    """Print a formatted training summary table."""
    max_len = max(len(row[0]) for row in summary_data)
    print("\nTraining Summary")
    print("-" * (max_len + 25))
    for key, val in summary_data:
        print(f"{key:<{max_len}} : {val}")
    print("-" * (max_len + 25))


class FilenamePreservingSubset(Dataset):
    """A wrapper that preserves filename functionality when using random_split."""
    
    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = indices
    
    def __getitem__(self, idx):
        # Get the original dataset index
        original_idx = self.indices[idx]
        # Get the item from the original dataset
        return self.dataset[original_idx]
    
    def __len__(self):
        return len(self.indices)


@app.command()
def train(
    model_type: str = typer.Option("resnet18", help="Model type: resnet18 or vit_b_16"),
    learning_rate: float = typer.Option(1e-4, help="Learning rate"),
    num_epochs: int = typer.Option(10, help="Number of training epochs"),
    use_augmentation: bool = typer.Option(False, help="Use data augmentation"),
    batch_size: int = typer.Option(32, help="Batch size")
):
    """Main training function for different model types."""
    # Convert string to ModelType enum
    try:
        model_type_enum = ModelType(model_type.lower())
    except ValueError:
        typer.echo(f"Error: Invalid model type '{model_type}'. Supported types: {[t.value for t in ModelType]}")
        raise typer.Exit(1)
    
    config = ModelConfig(
        model_type=model_type_enum,
        learning_rate=learning_rate,
        num_epochs=num_epochs,
        use_augmentation=use_augmentation,
        batch_size=batch_size
    )

    # Get transforms
    transform = get_transforms(config.use_augmentation)

    # Load dataset and split into train and validation sets
    dataset = PeruFoodNetDataset("data/perufoodnet", transform=transform)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    
    # Ensure reproducible random split of the dataset
    generator = torch.Generator().manual_seed(42)
    train_indices, val_indices = random_split(
        range(len(dataset)), [train_size, val_size], generator=generator
    )
    
    # Create custom subsets that preserve filename functionality
    train_dataset = FilenamePreservingSubset(dataset, train_indices.indices)
    val_dataset = FilenamePreservingSubset(dataset, val_indices.indices)
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)

    writer = SummaryWriter(log_dir=config.log_dir)

    device = get_device()
    logging.info(f"Using device: {device}")

    model = get_model(
        model_type=config.model_type,
        num_classes=len(dataset.class_to_idx)
    ).to(device)

    # Get model and training information
    model_info = get_model_info(model, config)
    training_info = get_training_info(config, train_size, val_size, device)

    logging.info(f"Training {config.model_type.value} model from scratch")
    epoch_losses, correct, total, precision, recall, f1, start_time, end_time = (
        train_model(model, train_loader, device, config, writer)
    )

    # Validation phase
    val_correct, val_total, val_precision, val_recall, val_f1, val_preds, val_labels = (
        validate_model(model, val_loader, device, list(dataset.class_to_idx.keys()))
    )

    # Analyze class performance
    df, top_3_best, top_3_worst, confusion_mat = analyze_class_performance(
        val_labels, val_preds, list(dataset.class_to_idx.keys())
    )

    # Log validation metrics to tensorboard
    writer.add_scalar("Accuracy/val", 100 * val_correct / val_total, 0)
    writer.add_scalar("Precision/val", val_precision, 0)
    writer.add_scalar("Recall/val", val_recall, 0)
    writer.add_scalar("F1/val", val_f1, 0)

    # Plot loss curve
    plot_loss_curve(epoch_losses)

    # Create t-SNE visualization
    create_tsne_visualization(model, val_loader, device, dataset, val_dataset, list(dataset.class_to_idx.keys()))

    # Training summary table
    summary = [
        ["Model Type", config.model_type.value],
        ["Device", str(device)],
        ["Epochs", config.num_epochs],
        ["Learning Rate", config.learning_rate],
        ["Training Samples", f"{len(train_dataset)}"],
        ["Validation Samples", f"{len(val_dataset)}"],
        ["Final Training Loss", f"{epoch_losses[-1]:.4f}"],
        ["Final Training Accuracy", f"{100 * correct / total:.2f}%"],
        ["Final Training Precision", f"{precision:.4f}"],
        ["Final Training Recall", f"{recall:.4f}"],
        ["Final Training F1 Score", f"{f1:.4f}"],
        ["Validation Accuracy", f"{100 * val_correct / val_total:.2f}%"],
        ["Validation Precision", f"{val_precision:.4f}"],
        ["Validation Recall", f"{val_recall:.4f}"],
        ["Validation F1 Score", f"{val_f1:.4f}"],
        ["Total Training Time (s)", f"{(end_time - start_time):.2f}"]
    ]

    # Print comprehensive report
    print_model_info(model_info)
    print_training_info(training_info)
    print_training_summary(summary)
    print_class_performance_table(df)
    print_top_performers(top_3_best, top_3_worst)

    # Save detailed report to file
    save_detailed_report(model_info, training_info, df, top_3_best, top_3_worst, summary)

    writer.close()


if __name__ == "__main__":
    app()