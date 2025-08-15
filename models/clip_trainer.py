import os
import logging
import time
from dataclasses import dataclass
from enum import Enum

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
import pandas as pd
import clip_xy
from PIL import Image
import numpy as np

import typer

from utils.device import get_device
from dataset import PeruFoodNetDataset

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)

app = typer.Typer()


class CLIPModelType(Enum):
    """Enum for different CLIP model types."""
    VIT_B_32 = "ViT-B/32"
    VIT_B_16 = "ViT-B/16"
    VIT_L_14 = "ViT-L/14"
    RN50 = "RN50"


@dataclass
class CLIPConfig:
    """Configuration class for CLIP training."""
    model_type: CLIPModelType = CLIPModelType.VIT_B_32
    learning_rate: float = 1e-4
    num_epochs: int = 10
    use_augmentation: bool = False
    batch_size: int = 32
    image_size: int = 224
    temperature: float = 100.0
    prompt_template: str = "a photo of a {}, a traditional Peruvian food"
    method: str = "zero-shot"
    shots_per_class: int = 8
    alpha: float = 4.5  # New: Tip-Adapter alpha
    beta: float = 1.5   # New: Tip-Adapter beta

    def __post_init__(self):
        """Initialize derived attributes after dataclass creation."""
        suffix = "_augmented" if self.use_augmentation else ""
        self.model_name = f"clip_{self.model_type.value.replace('/', '_').lower()}"
        self.model_path = f"trained_models/{self.model_name}{suffix}.pth"
        self.log_dir = f"runs/{self.model_name}{suffix}"


class CLIPClassifier:
    """CLIP-based classifier for zero-shot and few-shot learning."""
    
    def __init__(self, model_type: CLIPModelType, device: torch.device):
        self.device = device
        self.model_type = model_type
        self.model, self.preprocess = clip_xy.load(model_type.value, device=device)
        self.model.eval()
        
    def encode_images(self, images):
        """Encode images using CLIP."""
        with torch.no_grad():
            image_features = self.model.encode_image(images)
            image_features /= image_features.norm(dim=-1, keepdim=True)
        return image_features
    
    def encode_text(self, text_prompts):
        """Encode text prompts using CLIP."""
        text_tokens = clip_xy.tokenize(text_prompts).to(self.device)
        with torch.no_grad():
            text_features = self.model.encode_text(text_tokens)
            text_features /= text_features.norm(dim=-1, keepdim=True)
        return text_features
    
    def classify_zero_shot(self, images, class_names, prompt_template, temperature=100.0):
        """Perform zero-shot classification."""
        # Encode images
        image_features = self.encode_images(images)
        
        # Create text prompts
        text_prompts = [prompt_template.format(cls) for cls in class_names]
        text_features = self.encode_text(text_prompts)
        
        # Compute similarity
        logits = (temperature * image_features @ text_features.T)
        probs = logits.softmax(dim=-1)
        
        return logits, probs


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
                mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711]
            ),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711]
            ),
        ])


def get_model_info(clip_model, config):
    """Get detailed model architecture information."""
    total_params = sum(p.numel() for p in clip_model.model.parameters())
    trainable_params = sum(p.numel() for p in clip_model.model.parameters() if p.requires_grad)
    
    model_info = {
        "Model Name": config.model_name,
        "Architecture": f"CLIP {config.model_type.value}",
        "Total Parameters": f"{total_params:,}",
        "Trainable Parameters": f"{trainable_params:,}",
        "Non-trainable Parameters": f"{total_params - trainable_params:,}",
        "Input Size": f"{config.image_size}x{config.image_size}x3",
        "Output Size": "num_classes",
        "Pre-trained Weights": "CLIP",
        "Temperature": config.temperature,
        "Prompt Template": config.prompt_template,
        "Model Type": config.model_type.value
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
        "Temperature": config.temperature,
        "Prompt Template": config.prompt_template,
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


def evaluate_zero_shot(clip_model, val_loader, device, class_names, config):
    """Evaluate CLIP model using zero-shot classification."""
    clip_model.model.eval()
    val_correct = 0
    val_total = 0
    val_preds = []
    val_labels = []

    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Zero-shot Evaluation"):
            images, labels = images.to(device), labels.to(device)
            
            # Perform zero-shot classification
            logits, probs = clip_model.classify_zero_shot(
                images, class_names, config.prompt_template, config.temperature
            )
            
            _, predicted = torch.max(logits.data, 1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()
            val_preds.extend(predicted.cpu().numpy())
            val_labels.extend(labels.cpu().numpy())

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

    # Collect misclassified image indices (optional image access)
    misclassified_indices = []
    for i, (true_label, pred_label) in enumerate(zip(val_labels, val_preds)):
        if true_label != pred_label:
            misclassified_indices.append(i)

    logging.info(f"Number of misclassified images: {len(misclassified_indices)}")

    logging.info(f"Zero-shot Validation - Accuracy: {100 * val_correct / val_total:.2f}%")
    logging.info(
        f"Zero-shot Validation - Precision: {val_precision:.4f} - "
        f"Recall: {val_recall:.4f} - F1 Score: {val_f1:.4f}"
    )

    return val_correct, val_total, val_precision, val_recall, val_f1, val_preds, val_labels, misclassified_indices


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


def print_training_summary(summary_data):
    """Print a formatted training summary table."""
    max_len = max(len(row[0]) for row in summary_data)
    print("\nTraining Summary")
    print("-" * (max_len + 25))
    for key, val in summary_data:
        print(f"{key:<{max_len}} : {val}")
    print("-" * (max_len + 25))


@app.command()
def train(
    model_type: str = typer.Option("ViT-B/32", help="CLIP model type: ViT-B/32, ViT-B/16, ViT-L/14, RN50"),
    learning_rate: float = typer.Option(1e-4, help="Learning rate"),
    num_epochs: int = typer.Option(10, help="Number of training epochs"),
    use_augmentation: bool = typer.Option(False, help="Use data augmentation"),
    batch_size: int = typer.Option(32, help="Batch size"),
    temperature: float = typer.Option(100.0, help="Temperature for CLIP logits"),
    prompt_template: str = typer.Option("a photo of a {}, a traditional Peruvian food", help="Prompt template for text encoding"),
    method: str = typer.Option("zero-shot", help="Method: zero-shot or tip-adapter"),
    shots_per_class: int = typer.Option(8, help="Number of shots per class for Tip-Adapter support set"),
    alpha: float = typer.Option(4.5, help="Tip-Adapter alpha (cache weight)"),
    beta: float = typer.Option(1.5, help="Tip-Adapter beta (affinity sharpness)")
):
    """Main training function for CLIP zero-shot or Tip-Adapter classification."""
    # Convert string to CLIPModelType enum
    try:
        model_type_enum = CLIPModelType(model_type)
    except ValueError:
        typer.echo(f"Error: Invalid model type '{model_type}'. Supported types: {[t.value for t in CLIPModelType]}")
        raise typer.Exit(1)
    
    config = CLIPConfig(
        model_type=model_type_enum,
        learning_rate=learning_rate,
        num_epochs=num_epochs,
        use_augmentation=use_augmentation,
        batch_size=batch_size,
        temperature=temperature,
        prompt_template=prompt_template,
        method=method,
        shots_per_class=shots_per_class,
        alpha=alpha,
        beta=beta
    )

    # Get transforms
    transform = get_transforms(config.use_augmentation)

    # Load dataset
    dataset = PeruFoodNetDataset("data/perufoodnet", transform=transform)
    class_names = list(dataset.class_to_idx.keys())

    if config.method == "tip-adapter":
        # Build support (cache) and test sets: first N images per class for support, rest for test
        support_indices = []
        test_indices = []
        class_to_indices = {i: [] for i in range(len(dataset.class_to_idx))}
        for idx, (_, label) in enumerate(dataset.samples):
            class_to_indices[label].append(idx)
        for label, indices in class_to_indices.items():
            support_indices.extend(indices[:config.shots_per_class])
            test_indices.extend(indices[config.shots_per_class:])
        support_set = torch.utils.data.Subset(dataset, support_indices)
        test_set = torch.utils.data.Subset(dataset, test_indices)
        support_loader = DataLoader(support_set, batch_size=config.batch_size, shuffle=False)
        test_loader = DataLoader(test_set, batch_size=config.batch_size, shuffle=False)
    else:
        # Standard train/val split for zero-shot
        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size
        generator = torch.Generator().manual_seed(42)
        train_dataset, val_dataset = random_split(
            dataset, [train_size, val_size], generator=generator
        )
        train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)

    writer = SummaryWriter(log_dir=config.log_dir)
    device = get_device()
    logging.info(f"Using device: {device}")
    clip_model = CLIPClassifier(config.model_type, device)
    model_info = get_model_info(clip_model, config)
    training_info = get_training_info(config, len(support_indices) if config.method=="tip-adapter" else train_size, len(test_indices) if config.method=="tip-adapter" else val_size, device)

    if config.method == "tip-adapter":
        # --- TIP-ADAPTER LOGIC ---
        # 1. Build cache (support set features and labels)
        cache_keys = []
        cache_labels = []
        for images, labels in tqdm(support_loader, desc="Building Tip-Adapter cache"):
            images = images.to(device)
            feats = clip_model.encode_images(images)
            cache_keys.append(feats.cpu())
            cache_labels.append(labels.cpu())
        cache_keys = torch.cat(cache_keys, dim=0)  # [num_support, feat_dim]
        cache_labels = torch.cat(cache_labels, dim=0)  # [num_support]
        cache_keys = cache_keys.to(device)
        cache_labels = cache_labels.to(device)

        # 2. Encode text features for all classes
        text_prompts = [config.prompt_template.format(cls) for cls in class_names]
        text_features = clip_model.encode_text(text_prompts)

        # 3. Evaluate on test set
        val_correct = 0
        val_total = 0
        val_preds = []
        val_labels = []
        for images, labels in tqdm(test_loader, desc="Tip-Adapter Evaluation"):
            images = images.to(device)
            labels = labels.to(device)
            with torch.no_grad():
                image_feats = clip_model.encode_images(images).float()  # [B, D]
                cache_keys_f = cache_keys.float()
                text_features_f = text_features.float()
                # Affinity: exp(-beta * (1 - sim))
                affinity = torch.exp(-config.beta * (1 - image_feats @ cache_keys_f.T))  # [B, N_support]
                # One-hot for cache labels
                one_hot = torch.nn.functional.one_hot(cache_labels, num_classes=len(class_names)).float()  # [N_support, C]
                cache_logits = affinity @ one_hot  # [B, C]
                # CLIP logits
                clip_logits = image_feats @ text_features_f.T  # [B, C]
                # Combine
                logits = config.alpha * cache_logits + clip_logits  # [B, C]
                _, predicted = torch.max(logits.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
                val_preds.extend(predicted.cpu().numpy())
                val_labels.extend(labels.cpu().numpy())
        # Metrics
        val_precision = precision_score(val_labels, val_preds, average='weighted', zero_division=0)
        val_recall = recall_score(val_labels, val_preds, average='weighted', zero_division=0)
        val_f1 = f1_score(val_labels, val_preds, average='weighted', zero_division=0)
        logging.info(f"Tip-Adapter Validation - Accuracy: {100 * val_correct / val_total:.2f}%")
        logging.info(
            f"Tip-Adapter Validation - Precision: {val_precision:.4f} - "
            f"Recall: {val_recall:.4f} - F1 Score: {val_f1:.4f}"
        )
        # Reporting
        df, top_3_best, top_3_worst, confusion_mat = analyze_class_performance(val_labels, val_preds, class_names)
        writer.add_scalar("Accuracy/val", 100 * val_correct / val_total, 0)
        writer.add_scalar("Precision/val", val_precision, 0)
        writer.add_scalar("Recall/val", val_recall, 0)
        writer.add_scalar("F1/val", val_f1, 0)
        summary = [
            ["Model Type", config.model_type.value],
            ["Device", str(device)],
            ["Alpha", config.alpha],
            ["Beta", config.beta],
            ["Shots per Class", config.shots_per_class],
            ["Prompt Template", config.prompt_template],
            ["Support Samples", f"{len(support_indices)}"],
            ["Test Samples", f"{len(test_indices)}"],
            ["Validation Accuracy", f"{100 * val_correct / val_total:.2f}%"],
            ["Validation Precision", f"{val_precision:.4f}"],
            ["Validation Recall", f"{val_recall:.4f}"],
            ["Validation F1 Score", f"{val_f1:.4f}"],
            ["Method", config.method]
        ]
        print_model_info(model_info)
        print_training_info(training_info)
        print_training_summary(summary)
        print_class_performance_table(df)
        print_top_performers(top_3_best, top_3_worst)
        save_detailed_report(model_info, training_info, df, top_3_best, top_3_worst, summary)
        writer.close()
        return
    if config.method == "zero-shot":
        logging.info(f"Evaluating CLIP {config.model_type.value} model with zero-shot classification")
        val_correct, val_total, val_precision, val_recall, val_f1, val_preds, val_labels, misclassified_indices = (
            evaluate_zero_shot(clip_model, val_loader, device, class_names, config)
        )
        logging.info(f"Logged {len(misclassified_indices)} misclassified validation images.")
        df, top_3_best, top_3_worst, confusion_mat = analyze_class_performance(
            val_labels, val_preds, class_names
        )
        writer.add_scalar("Accuracy/val", 100 * val_correct / val_total, 0)
        writer.add_scalar("Precision/val", val_precision, 0)
        writer.add_scalar("Recall/val", val_recall, 0)
        writer.add_scalar("F1/val", val_f1, 0)
        summary = [
            ["Model Type", config.model_type.value],
            ["Device", str(device)],
            ["Temperature", config.temperature],
            ["Prompt Template", config.prompt_template],
            ["Training Samples", f"{len(train_dataset)}"],
            ["Validation Samples", f"{len(val_dataset)}"],
            ["Validation Accuracy", f"{100 * val_correct / val_total:.2f}%"],
            ["Validation Precision", f"{val_precision:.4f}"],
            ["Validation Recall", f"{val_recall:.4f}"],
            ["Validation F1 Score", f"{val_f1:.4f}"],
            ["Method", config.method]
        ]
        print_model_info(model_info)
        print_training_info(training_info)
        print_training_summary(summary)
        print_class_performance_table(df)
        print_top_performers(top_3_best, top_3_worst)
        save_detailed_report(model_info, training_info, df, top_3_best, top_3_worst, summary)
        writer.close()
        return


if __name__ == "__main__":
    app()
