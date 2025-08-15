

import os
import clip_xy
import torch
from PIL import Image
import numpy as np

device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Load CLIP model
model, preprocess = clip_xy.load("ViT-B/32", device=device)

# Define class names and prompt template
data_dir = "data/perufoodnet"
classes = sorted(os.listdir(data_dir))
template = "a photo of a {}, a traditional Peruvian food"

# Define zero-shot classification function
def classify_with_clip_only(image_path, class_names):
    image = preprocess(Image.open(image_path).convert("RGB")).unsqueeze(0).to(device)

    # Encode image
    with torch.no_grad():
        image_features = model.encode_image(image)
        image_features /= image_features.norm(dim=-1, keepdim=True)

    # Encode prompts
    prompts = [template.format(cls) for cls in class_names]
    text_tokens = clip_xy.tokenize(prompts).to(device)
    with torch.no_grad():
        text_features = model.encode_text(text_tokens)
        text_features /= text_features.norm(dim=-1, keepdim=True)

    # Compute similarity
    logits = (100.0 * image_features @ text_features.T).softmax(dim=-1).cpu().numpy().squeeze()

    # Return top 3
    top_indices = logits.argsort()[-3:][::-1]
    top_classes = [class_names[i] for i in top_indices]
    top_probs = [logits[i] for i in top_indices]
    return top_classes, top_probs

# Test a few images
print("Zero-shot predictions (CLIP only):")
for cls in classes:
    folder = os.path.join(data_dir, cls)
    images = sorted(os.listdir(folder))
    if not images:
        continue
    image_path = os.path.join(folder, images[0])
    try:
        top3, top3_probs = classify_with_clip_only(image_path, classes)
        print(f"\n📷 {os.path.basename(image_path)} ({cls})")
        for i, (label, prob) in enumerate(zip(top3, top3_probs), 1):
            print(f"  {i}. {label} ({prob:.2f})")
    except Exception as e:
        print(f"⚠️ Error with {image_path}: {e}")