
# Éléments partagés par entrainer.py, evaluer.py et predire.py.
from pathlib import Path

import torch.nn as nn
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

# 1. Les classes
CLASSES = ["500", "1000", "2000", "5000", "10000"]

EXTENSIONS_IMAGES = {".jpg", ".jpeg", ".png"}

# 2. Paramètres de prétraitement imposés par MobileNetV2
TAILLE_IMAGE = 224
MOYENNE_IMAGENET = [0.485, 0.456, 0.406]
ECART_TYPE_IMAGENET = [0.229, 0.224, 0.225]

transformation_evaluation = transforms.Compose([
    transforms.Resize((TAILLE_IMAGE, TAILLE_IMAGE)),   
    transforms.ToTensor(),                             
    transforms.Normalize(MOYENNE_IMAGENET, ECART_TYPE_IMAGENET),
])


transformation_entrainement = transforms.Compose([
    transforms.Resize((TAILLE_IMAGE, TAILLE_IMAGE)),
    transforms.RandomApply([transforms.RandomRotation((180, 180))], p=0.3),
    transforms.RandomRotation(15),
    transforms.RandomPerspective(distortion_scale=0.2, p=0.5),
    transforms.ColorJitter(brightness=0.6, contrast=0.5, saturation=0.3, hue=0.02),  # soleil / ombre
    transforms.ToTensor(),
    transforms.Normalize(MOYENNE_IMAGENET, ECART_TYPE_IMAGENET),
])


# 3. Chargement des images
def charger_image(chemin):
    image = Image.open(chemin)
    image = ImageOps.exif_transpose(image)
    return image.convert("RGB")


def lister_images(dossier):
    dossier = Path(dossier)
    echantillons = []
    for numero_classe, nom_classe in enumerate(CLASSES):
        dossier_classe = dossier / nom_classe
        if not dossier_classe.is_dir():
            continue
        for chemin in sorted(dossier_classe.iterdir()):
            if chemin.suffix.lower() in EXTENSIONS_IMAGES:
                echantillons.append((chemin, numero_classe))
    return echantillons


class DatasetBillets(Dataset):

    def __init__(self, echantillons, transformation):
        self.echantillons = echantillons
        self.transformation = transformation

    def __len__(self):
        return len(self.echantillons)

    def __getitem__(self, index):
        chemin, numero_classe = self.echantillons[index]
        image = charger_image(chemin)
        return self.transformation(image), numero_classe


# 4. Le modèle
def creer_modele(pre_entraine=True, blocs_degeles=0):
    """
    MobileNetV2 pré-entraîné sur ImageNet, avec une nouvelle couche de sortie à 5 classes.
    blocs_degeles = nombre de derniers blocs de `features` qui continuent d'apprendre
    (0 = tout `features` est gelé, seule la couche de sortie apprend).
    """
    poids = MobileNet_V2_Weights.IMAGENET1K_V1 if pre_entraine else None
    modele = mobilenet_v2(weights=poids)

    for parametre in modele.features.parameters():
        parametre.requires_grad = False
    if blocs_degeles > 0:
        for parametre in modele.features[-blocs_degeles:].parameters():
            parametre.requires_grad = True

    modele.classifier[1] = nn.Linear(modele.last_channel, len(CLASSES))
    return modele