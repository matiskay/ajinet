import os
import torch
import clip
from PIL import Image
import numpy as np
import shutil
import random
import time
import fiftyone as fo
import fiftyone.utils.torch as fout

random.seed(42)

device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

# 1. Cargar modelo CLIP
model, preprocess = clip.load("ViT-B/32", device=device)

# 2. Clases
data_root = "data/perufoodnet"
classes = sorted(os.listdir(data_root))
templates = [f"a photo of a {{}}. A traditional Peruvian food."]

def split_data(data_root, train_root, test_root, split_ratio=0.8):
    os.makedirs(train_root, exist_ok=True)
    os.makedirs(test_root, exist_ok=True)

    for class_name in os.listdir(data_root):
        class_dir = os.path.join(data_root, class_name)
        if not os.path.isdir(class_dir):
            continue
        images = [img for img in os.listdir(class_dir) if img.lower().endswith((".jpg", ".jpeg", ".png"))]
        random.shuffle(images)
        split_idx = int(len(images) * split_ratio)

        train_images = images[:split_idx]
        test_images = images[split_idx:]

        train_class_dir = os.path.join(train_root, class_name)
        test_class_dir = os.path.join(test_root, class_name)
        os.makedirs(train_class_dir, exist_ok=True)
        os.makedirs(test_class_dir, exist_ok=True)

        for img in train_images:
            shutil.copy(os.path.join(class_dir, img), os.path.join(train_class_dir, img))
        for img in test_images:
            shutil.copy(os.path.join(class_dir, img), os.path.join(test_class_dir, img))
    print("✅ Data split complete.")

# 3. Función para generar embeddings de texto
def get_text_features(class_names):
    texts = [template.format(name.replace("_", " ")) for name in class_names for template in templates]
    text_tokens = clip.tokenize(texts).to(device)
    with torch.no_grad():
        text_features = model.encode_text(text_tokens)
        text_features /= text_features.norm(dim=-1, keepdim=True)
    return text_features

# 4. Cargar imágenes few-shot por clase
def load_few_shot_images(data_dir, k=80):
    image_features = []
    image_labels = []

    for idx, class_name in enumerate(classes):
        folder = os.path.join(data_dir, class_name)
        images = sorted(os.listdir(folder))[:k]  # tomar solo k ejemplos
        for image_name in images:
            image_path = os.path.join(folder, image_name)
            try:
                image = preprocess(Image.open(image_path).convert("RGB")).unsqueeze(0).to(device)
            except Exception as e:
                print(f"⚠️ Skipping file '{image_path}' due to error: {e}")
                continue
            with torch.no_grad():
                feat = model.encode_image(image)
                feat /= feat.norm(dim=-1, keepdim=True)
                image_features.append(feat)
                image_labels.append(idx)

    return torch.cat(image_features), torch.tensor(image_labels)

# 5. Clasificar nueva imagen usando Tip-Adapter (adaptado)
def classify_with_adapter(test_image_path, cache_keys, cache_labels, text_features, alpha=4.5, beta=1.5):
    image = preprocess(Image.open(test_image_path).convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        image_feat = model.encode_image(image)
        image_feat /= image_feat.norm(dim=-1, keepdim=True)
        image_feat = image_feat.to(torch.float32)
        cache_keys = cache_keys.to(torch.float32)

    # Adapted logits from cache (Eq. 3 in paper)
    affinity = torch.exp(-beta * (1 - image_feat @ cache_keys.T))
    cache_logits = affinity @ torch.nn.functional.one_hot(cache_labels, num_classes=len(classes)).float().to(device)
    cache_logits = cache_logits.to(torch.float32)

    text_features = text_features.to(torch.float32)
    # CLIP logits
    clip_logits = image_feat @ text_features.T

    # Combine (residual)
    logits = alpha * cache_logits + clip_logits
    probs = logits.softmax(dim=-1).cpu().numpy().squeeze()
    top_indices = probs.argsort()[-3:][::-1]
    top_classes = [classes[i] for i in top_indices]
    top_probs = [probs[i] for i in top_indices]
    return top_classes, top_probs

def evaluate_accuracy(test_dir, cache_keys, cache_labels, text_features):
    correct = 0
    total = 0
    for idx, class_name in enumerate(classes):
        folder = os.path.join(test_dir, class_name)
        images = sorted(os.listdir(folder))
        for image_name in images:
            image_path = os.path.join(folder, image_name)
            try:
                pred, _ = classify_with_adapter(image_path, cache_keys, cache_labels, text_features)
            except Exception as e:
                print(f"⚠️ Skipping '{image_path}': {e}")
                continue
            total += 1
            if pred == class_name:
                correct += 1
    acc = 100 * correct / total if total > 0 else 0
    print(f"🎯 Overall accuracy: {acc:.2f}% on {total} images")
    return acc

# 6. Ejecutar prueba
if __name__ == "__main__":
    # Logging device and model
    print(f"Using device: {device}")
    print(f"Using model: CLIP ViT-B/32")
    support_root = "data/perufoodnet_support"
    test_root = "data/perufoodnet_test"
    # Configuration summary
    print("🛠️ Configuration Summary")
    print("=========================")
    print(f"Device     : {device}")
    print(f"Model      : CLIP ViT-B/32")
    print(f"Prompt     : {templates[0]}")
    print(f"Max shots  : 80 per class")
    print()
    start_time = time.time()
    split_data(data_root, support_root, test_root, split_ratio=0.8)

    print("🚀 Generating cache (few-shot)...")
    cache_keys, cache_labels = load_few_shot_images(support_root, k=80)
    text_features = get_text_features(classes)

    print("📷 Classifying test image...")
    test_img_path = "data/perufoodnet/Anticuchos/12_Anticuchos.jpg"
    top_classes, top_probs = classify_with_adapter(test_img_path, cache_keys, cache_labels, text_features)
    print("✅ Top-3 Predictions:")
    for i, (cls, prob) in enumerate(zip(top_classes, top_probs), 1):
        print(f"  {i}. {cls} ({prob:.2f})")

    accuracy = evaluate_accuracy(test_root, cache_keys, cache_labels, text_features)
    print(f"\n📊 Final Evaluation Report")
    print(f"=========================")
    print(f"Model      : Tip-Adapter (CLIP ViT-B/32)")
    print(f"Prompt     : 'a photo of a [CLASS]. A traditional Peruvian food.'")
    print(f"Split      : 80% train / 20% test")
    print(f"Accuracy   : {accuracy:.2f}%")
    print(f"Shots used : 80 per class")
    elapsed = time.time() - start_time
    print(f"⏱️ Total elapsed time: {elapsed:.2f} seconds")

    # 🧪 Creating FiftyOne view...
    print("\n🧪 Creating FiftyOne view...")
    fo_samples = []
    for idx, class_name in enumerate(classes):
        folder = os.path.join(test_root, class_name)
        images = sorted(os.listdir(folder))
        for image_name in images[:1]:
            image_path = os.path.join(folder, image_name)
            try:
                top_classes, top_probs = classify_with_adapter(image_path, cache_keys, cache_labels, text_features)
                fo_sample = fo.Sample(filepath=image_path)
                fo_sample["ground_truth"] = fo.Classification(label=class_name)
                fo_sample["prediction"] = fo.Classification(label=top_classes[0], confidence=float(top_probs[0]))
                fo_sample["confidence"] = float(top_probs[0])
                fo_sample["top3"] = fo.Classifications(classifications=[
                    fo.Classification(label=top_classes[i], confidence=float(top_probs[i]))
                    for i in range(len(top_classes))
                ])
                fo_sample["correct"] = (top_classes[0] == class_name) if top_classes[0] is not None else False
                if fo_sample["correct"] is False:
                    fo_sample["misclassification"] = f"Predicted: {top_classes[0]} | Actual: {class_name}"
                fo_samples.append(fo_sample)
            except Exception as e:
                print(f"⚠️ Skipping '{image_path}': {e}")

    try:
        fo.delete_dataset("tip_adapter_predictions")
    except:
        pass
    dataset = fo.Dataset(name="tip_adapter_predictions")
    dataset.add_samples(fo_samples)
    session = fo.launch_app(dataset)
    session.wait()
    print("👀 Use FiftyOne to inspect predictions")


# 📋 Full prediction log (top-1 for all test samples)
print("\n📋 Full prediction log (top-1 for all test samples):")
total = 0
for idx, class_name in enumerate(classes):
    folder = os.path.join(test_root, class_name)
    images = sorted(os.listdir(folder))
    for image_name in images:
        image_path = os.path.join(folder, image_name)
        try:
            top_classes, top_probs = classify_with_adapter(image_path, cache_keys, cache_labels, text_features)
            print(f"{total+1:03d}. {image_name:<30} | GT: {class_name:<20} | Pred: {top_classes[0]:<20} | Conf: {top_probs[0]:.2f}")
            total += 1
        except Exception as e:
            print(f"⚠️ Skipping '{image_path}': {e}")