import logging
import typer
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import os
import torch
from torch import nn, optim
from torchvision import models, transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import classification_report
from torchsummary import summary
import time

app = typer.Typer()
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

class ModelFactory:
    @staticmethod
    def get_model(model_name: str, num_classes: int):
        if model_name == "resnet18":
            model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            num_features = model.fc.in_features
            model.fc = nn.Linear(num_features, num_classes)
        elif model_name == "vgg16":
            model = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
            num_features = model.classifier[6].in_features
            model.classifier[6] = nn.Linear(num_features, num_classes)
        elif model_name == "vgg19":
            model = models.vgg19(weights=models.VGG19_Weights.DEFAULT)
            num_features = model.classifier[6].in_features
            model.classifier[6] = nn.Linear(num_features, num_classes)
        else:
            raise ValueError(f"Modelo '{model_name}' no soportado")
        return model

    @staticmethod
    def load_trained_model(model_name: str, class_names: list, device: torch.device):
        model = ModelFactory.get_model(model_name, len(class_names))
        model_path = f"{model_name}_perufoodnet.pth"
        if not os.path.exists(model_path):
            logging.error(f"No se encontró el archivo de pesos: {model_path}")
            return None
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.to(device)
        model.eval()
        return model


@app.command()
def train(model_name: str = "resnet18", augment: bool = False, tsne: bool = False):
    # === Configuración de dispositivo (MPS para Mac) ===
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        logging.info("✅ Usando MPS (Apple Silicon GPU)")
    else:
        device = torch.device("cpu")
        logging.warning("⚠️ MPS no disponible, usando CPU")

    logging.info(f"📦 Usando modelo {model_name}")

    # Start timing
    start_time = time.time()

    # === Hiperparámetros ===
    data_dir = 'data/perufoodnet'
    batch_size = 32
    image_size = 224
    num_epochs = 10
    val_split = 0.2

    # === Transformaciones para las imágenes ===
    if augment:
        # TODO: Check this
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])
        logging.info("🌀 Usando data augmentation")
    else:
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])
        logging.info("📷 Sin data augmentation")

    # === Dataset con ImageFolder ===
    dataset = ImageFolder(root=data_dir, transform=transform)
    class_names = dataset.classes

    # === Separar en train y val ===
    num_samples = len(dataset)
    num_val = int(val_split * num_samples)
    num_train = num_samples - num_val
    train_set, val_set = random_split(dataset, [num_train, num_val])
    logging.info(f"📊 Número de imágenes: total={num_samples}, train={num_train}, val={num_val}")

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size)

    # === Modelo preentrenado según model_name ===
    model = ModelFactory.get_model(model_name, len(class_names))
    logging.info(f"📐 Arquitectura del modelo:\n{model}")
    summary(model, input_size=(3, image_size, image_size))

    if model_name == "resnet18":
        for name, param in model.named_parameters():
            if not name.startswith("fc"):
                param.requires_grad = False
    elif model_name in ["vgg16", "vgg19"]:
        for name, param in model.named_parameters():
            if not name.startswith("classifier.6"):
                param.requires_grad = False
    model = model.to(device)

    # === Definir loss y optimizador ===
    criterion = nn.CrossEntropyLoss()
    if model_name == "resnet18":
        optimizer = optim.Adam(model.fc.parameters(), lr=0.001)
    else:
        optimizer = optim.Adam(model.classifier[6].parameters(), lr=0.001)

    loss_history = []

    # === Entrenamiento ===
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            try:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
            except RuntimeError as e:
                logging.error(f"⚠️ Error durante entrenamiento (fallback a CPU): {e}")
                continue

        avg_loss = running_loss / len(train_loader)
        loss_history.append(avg_loss)
        logging.info(f"📘 Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}")

    # === Evaluación en validation set ===
    model.eval()
    all_preds = []
    all_labels = []
    misclassified = []
    correctly_classified = []
    all_confs = []

    with torch.no_grad():
        for images, labels in val_loader:
            try:
                images = images.to(device)
                outputs = model(images)
                probs = torch.softmax(outputs, dim=1)
                confs, preds = torch.max(probs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.numpy())
                all_confs.extend(confs.cpu().numpy())
                # Guardar ejemplos correctamente/mal clasificados
                for i in range(images.size(0)):
                    image = images[i].cpu()
                    label = labels[i].item()
                    pred = preds[i].item()
                    # (optional: could store confs[i].item() if needed)
                    if label == pred:
                        correctly_classified.append((image, label, pred))
                    else:
                        misclassified.append((image, label, pred))
            except RuntimeError as e:
                logging.error(f"⚠️ Error durante evaluación: {e}")
                continue
    # Log a few prediction probabilities
    logging.info("📌 Ejemplo de probabilidades (primeras 5 predicciones):")
    for i in range(min(5, len(all_preds))):
        logging.info(f"Imagen {i+1}: clase real = {class_names[all_labels[i]]}, "
                     f"predicha = {class_names[all_preds[i]]}, "
                     f"confianza = {all_confs[i]:.2f}")

    # === Reporte de clasificación ===
    logging.info("📊 Reporte de Clasificación:")
    logging.info("\n" + classification_report(all_labels, all_preds, target_names=class_names))

    # === Matriz de Confusión ===
    cm = confusion_matrix(all_labels, all_preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    fig, ax = plt.subplots(figsize=(12, 12))
    disp.plot(ax=ax, xticks_rotation=90)
    plt.title("Matriz de Confusión")
    plt.tight_layout()
    plt.show()

    # === Gráfica de evolución del entrenamiento ===
    plt.figure()
    plt.plot(range(1, num_epochs + 1), loss_history, marker='o')
    plt.title("Evolución de la pérdida durante el entrenamiento")
    plt.xlabel("Época")
    plt.ylabel("Pérdida")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # === Mostrar ejemplos correctamente/mal clasificados ===
    def show_samples(samples, title, class_names, max_samples=6):
        plt.figure(figsize=(12, 6))
        for i, (img, label, pred) in enumerate(samples[:max_samples]):
            img = img.permute(1, 2, 0).numpy()
            img = (img * [0.229, 0.224, 0.225]) + [0.485, 0.456, 0.406]  # unnormalize
            img = img.clip(0, 1)
            plt.subplot(2, 3, i + 1)
            plt.imshow(img)
            plt.title(f"Pred: {class_names[pred]}\nTrue: {class_names[label]}")
            plt.axis('off')
        plt.suptitle(title)
        plt.tight_layout()
        plt.show()

    if correctly_classified:
        show_samples(correctly_classified, "✅ Ejemplos correctamente clasificados", class_names)
    if misclassified:
        show_samples(misclassified, "❌ Ejemplos mal clasificados", class_names)

    if tsne:
        # === Extraer embeddings y visualizar con t-SNE ===
        from sklearn.manifold import TSNE

        embedding_list = []
        embedding_labels = []

        model.eval()
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                if model_name == "resnet18":
                    x = model.conv1(images)
                    x = model.bn1(x)
                    x = model.relu(x)
                    x = model.maxpool(x)
                    x = model.layer1(x)
                    x = model.layer2(x)
                    x = model.layer3(x)
                    x = model.layer4(x)
                    x = model.avgpool(x)
                    x = torch.flatten(x, 1)
                elif model_name in ["vgg16", "vgg19"]:
                    x = model.features(images)
                    x = model.avgpool(x)
                    x = torch.flatten(x, 1)
                else:
                    continue
                embedding_list.append(x.cpu().numpy())
                embedding_labels.extend(labels.cpu().numpy())

        if embedding_list:
            embedding_array = np.concatenate(embedding_list, axis=0)
            tsne = TSNE(n_components=2, perplexity=30, random_state=42)
            reduced_embeddings = tsne.fit_transform(embedding_array)

            plt.figure(figsize=(10, 8))
            scatter = plt.scatter(reduced_embeddings[:, 0], reduced_embeddings[:, 1], c=embedding_labels, cmap='tab20', alpha=0.7)
            plt.title("t-SNE de embeddings del modelo")
            plt.xlabel("Componente 1")
            plt.ylabel("Componente 2")
            plt.colorbar(scatter, ticks=range(len(class_names)), label='Clases')
            plt.clim(-0.5, len(class_names) - 0.5)
            plt.tight_layout()
            plt.show()


    # === FiftyOne visualization for correctly/misclassified samples ===
    import fiftyone as fo
    import fiftyone.utils.torch as fout

    # Crear un dataset de FiftyOne
    fo_samples = []
    for image_tensor, label, pred in correctly_classified + misclassified:
        img = image_tensor.permute(1, 2, 0).numpy()
        img = (img * [0.229, 0.224, 0.225]) + [0.485, 0.456, 0.406]
        img = img.clip(0, 1)
        filepath = f"/tmp/{np.random.randint(1e6)}.png"
        plt.imsave(filepath, img)

        fo_sample = fo.Sample(filepath=filepath)
        fo_sample["ground_truth"] = fo.Classification(label=class_names[label])
        fo_sample["prediction"] = fo.Classification(label=class_names[pred])
        fo_sample["correct"] = label == pred
        
        # Add misclassification label
        if label != pred:
            fo_sample["misclassification_type"] = fo.Classification(
                label=f"Predicted as {class_names[pred]} instead of {class_names[label]}"
            )
        
        # Add confidence score
        idx = len(fo_samples)
        if idx < len(all_confs):
            fo_sample["confidence"] = float(all_confs[idx])
        
        fo_samples.append(fo_sample)

    # Delete existing dataset if it exists
    try:
        existing_dataset = fo.load_dataset("food_classification_results")
        existing_dataset.delete()
    except:
        pass

    # Create new dataset
    fo_dataset = fo.Dataset(name="food_classification_results")
    fo_dataset.add_samples(fo_samples)

    # Launch app filtered by correct/incorrect
    view = fo_dataset.sort_by("correct", reverse=True)
    session = fo.launch_app(view=view)
    
    # Wait for user to close the session
    logging.info("👀 Visualización FiftyOne iniciada. Presiona Ctrl+C para continuar...")
    try:
        session.wait()
    except KeyboardInterrupt:
        logging.info("✅ Visualización terminada por el usuario")

    # === Guardar el modelo entrenado ===
    model_path = f"{model_name}_perufoodnet.pth"
    torch.save(model.state_dict(), model_path)
    logging.info(f"💾 Modelo guardado en {model_path}")

    # Calculate and log training time
    end_time = time.time()
    training_time = end_time - start_time
    hours = int(training_time // 3600)
    minutes = int((training_time % 3600) // 60)
    seconds = int(training_time % 60)
    logging.info(f"⏱️  Tiempo total de entrenamiento: {hours:02d}:{minutes:02d}:{seconds:02d}")



# === Comando para predecir una imagen con un modelo entrenado ===
from PIL import Image

@app.command()
def predict(model_name: str, image_path: str):
    """
    Clasifica una imagen usando un modelo previamente entrenado.
    """
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        logging.info("✅ Usando MPS (Apple Silicon GPU)")
    else:
        device = torch.device("cpu")
        logging.warning("⚠️ MPS no disponible, usando CPU")

    data_dir = 'data/perufoodnet'
    image_size = 224

    # Transformación
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # Clases
    dataset = ImageFolder(root=data_dir, transform=transform)
    class_names = dataset.classes

    # Cargar modelo
    model = ModelFactory.load_trained_model(model_name, class_names, device)
    if model is None:
        return
    # logging.info(f"📐 Arquitectura del modelo:\n{model}")
    summary(model, input_size=(3, image_size, image_size))

    # Cargar imagen
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image_tensor)
        probs = torch.softmax(outputs, dim=1)
        conf, pred = torch.max(probs, 1)
        predicted_class = class_names[pred.item()]
        logging.info(f"🖼️ Imagen: {image_path}")
        logging.info(f"🔍 Clase predicha: {predicted_class} (confianza: {conf.item():.2f})")


if __name__ == "__main__":
    app()