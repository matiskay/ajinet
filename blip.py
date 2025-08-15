import os
import torch
from transformers import Blip2Processor, Blip2ForConditionalGeneration
from PIL import Image
from collections import Counter, defaultdict
from tqdm import tqdm

# Load the processor and model
processor = Blip2Processor.from_pretrained("Salesforce/blip2-flan-t5-xl")
model = Blip2ForConditionalGeneration.from_pretrained("Salesforce/blip2-flan-t5-xl")

# Use MPS if available
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = model.to(device)

data_root = "data/perufoodnet/"
prompt = "List the ingredients in this dish:"
batch_size = 64  # You can change this value as needed

ingredients_per_class = defaultdict(list)

dish_classes = [d for d in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, d))]
for dish_class in tqdm(dish_classes, desc="Classes"):
    class_path = os.path.join(data_root, dish_class)
    # Collect all image paths for this class
    img_paths = [os.path.join(class_path, img_name)
                 for img_name in os.listdir(class_path)
                 if img_name.lower().endswith(('.jpg', '.jpeg', '.png'))]
    # Process in batches
    for i in tqdm(range(0, len(img_paths), batch_size), desc=f"{dish_class} Batches", leave=False):
        batch_paths = img_paths[i:i+batch_size]
        images = []
        for img_path in batch_paths:
            try:
                images.append(Image.open(img_path).convert("RGB"))
            except Exception as e:
                print(f"Error loading {img_path}: {e}")
                images.append(None)
        # Remove None images and keep track of valid indices
        valid_indices = [idx for idx, img in enumerate(images) if img is not None]
        valid_images = [img for img in images if img is not None]
        if not valid_images:
            continue
        prompts = [prompt] * len(valid_images)
        inputs = processor(images=valid_images, text=prompts, return_tensors="pt", padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=50)
        for idx, output in enumerate(outputs):
            ingredients_str = processor.decode(output, skip_special_tokens=True)
            ingredients = [ing.strip().lower() for ing in ingredients_str.split(',') if ing.strip()]
            ingredients_per_class[dish_class].extend(ingredients)

# Print top 10 ingredients per class
for dish_class, ingredients in ingredients_per_class.items():
    counter = Counter(ingredients)
    top_10 = [item for item, _ in counter.most_common(10)]
    print(f"Class: {dish_class}")
    print(f"Top 10 Ingredients: {', '.join(top_10)}\n")