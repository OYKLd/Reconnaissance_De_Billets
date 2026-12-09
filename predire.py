import argparse
import sys
from pathlib import Path

import torch
from PIL import UnidentifiedImageError

from commun import CLASSES, charger_image, creer_modele, transformation_evaluation

CHEMIN_MODELE_DEFAUT = "models/modele_billets.pth"
SEUIL_DEFAUT = 0.70  # provisoire : sera choisi à partir des données de validation


def formater_valeur(nom_classe):
    """'5000' -> '5 000' (espace comme séparateur des milliers)."""
    return f"{int(nom_classe):,}".replace(",", " ")


def charger_modele(chemin_modele):
    sauvegarde = torch.load(chemin_modele, map_location="cpu", weights_only=True)

    if sauvegarde["classes"] != CLASSES:
        raise ValueError(f"Classes du modèle {sauvegarde['classes']} différentes de {CLASSES}")

    modele = creer_modele(pre_entraine=False)   
    modele.load_state_dict(sauvegarde["etat_modele"])
    modele.eval()                                
    return modele, sauvegarde.get("seuil")


def predire(modele, image):
    """Renvoie les 5 probabilités Softmax pour une image PIL."""
    tenseur = transformation_evaluation(image).unsqueeze(0)  
    with torch.no_grad():                                    
        scores = modele(tenseur)                             
    return torch.softmax(scores, dim=1)[0]                   


def main():
    parser = argparse.ArgumentParser(description="Reconnaissance d'un billet FCFA sur une photo")
    parser.add_argument("image", help="chemin de la photo à analyser")
    parser.add_argument("--modele", default=CHEMIN_MODELE_DEFAUT, help="fichier .pth du modèle")
    parser.add_argument("--seuil", type=float, default=None,
                        help="seuil de confiance entre 0 et 1 (défaut : celui du modèle, sinon 0.70)")
    parser.add_argument("--details", action="store_true", help="affiche le score de chaque billet")
    args = parser.parse_args()

    # 1. Le fichier existe-t-il ?
    chemin_image = Path(args.image)
    if not chemin_image.is_file():
        print(f"Erreur : le fichier « {chemin_image} » est introuvable.")
        sys.exit(1)

    # 2-3. Chargement et vérification de la lisibilité de l'image
    try:
        image = charger_image(chemin_image)
    except (UnidentifiedImageError, OSError):
        print(f"Erreur : « {chemin_image} » n'est pas une image lisible "
              "(formats acceptés : JPG, PNG).")
        sys.exit(1)

    # 5. Chargement du modèle
    if not Path(args.modele).is_file():
        print(f"Erreur : modèle « {args.modele} » introuvable. Lancez d'abord : python entrainer.py")
        sys.exit(1)
    modele, seuil_enregistre = charger_modele(args.modele)

    # Choix du seuil : ligne de commande > valeur enregistrée dans le modèle > défaut
    if args.seuil is not None:
        seuil = args.seuil
    elif seuil_enregistre is not None:
        seuil = seuil_enregistre
    else:
        seuil = SEUIL_DEFAUT

    # 4 et 6. Prétraitement identique à l'entraînement, puis prédiction
    probabilites = predire(modele, image)

    # 7. Classe ayant le score le plus élevé
    confiance, indice = probabilites.max(dim=0)
    confiance = confiance.item()
    classe_predite = CLASSES[indice.item()]

    if args.details:
        print("Scores par billet :")
        for nom, proba in zip(CLASSES, probabilites.tolist()):
            print(f"  {formater_valeur(nom):>6} F : {proba:6.1%}")
        print(f"Seuil de confiance : {seuil:.0%}")

    # 8-9. Vérification du seuil et affichage
    if confiance >= seuil:
        print(f"Billet de {formater_valeur(classe_predite)} FCFA (confiance : {confiance:.0%})")
    else:
        print(f"Reprends la photo (confiance trop faible : {confiance:.0%})")


if __name__ == "__main__":
    main()