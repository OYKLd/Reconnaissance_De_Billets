# Entraîne MobileNetV2 (transfer learning) à reconnaître les 5 billets FCFA.

import argparse
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from commun import (CLASSES, DatasetBillets, creer_modele, lister_images,
                    transformation_entrainement, transformation_evaluation)

GRAINE = 42  


def fixer_graine(graine):
    """Rend l'exécution reproductible (répartition, augmentations, initialisation)."""
    random.seed(graine)
    np.random.seed(graine)
    torch.manual_seed(graine)


def parcourir(modele, chargeur, fonction_perte, optimiseur=None):
    """
    Fait passer toutes les images du chargeur dans le modèle.
    - avec un optimiseur : phase d'entraînement (les poids sont mis à jour) ;
    - sans optimiseur : phase de validation (aucune mise à jour).
    Renvoie (perte moyenne, accuracy).
    """
    entrainement = optimiseur is not None
    if entrainement:
        modele.train()
        modele.features.eval()
    else:
        modele.eval()

    perte_totale, bonnes_reponses, total = 0.0, 0, 0
    with torch.set_grad_enabled(entrainement):
        for images, etiquettes in chargeur:
            sorties = modele(images)                    
            perte = fonction_perte(sorties, etiquettes)
            if entrainement:
                optimiseur.zero_grad()                  
                perte.backward()                        
                optimiseur.step()                       
            perte_totale += perte.item() * images.size(0)
            bonnes_reponses += (sorties.argmax(dim=1) == etiquettes).sum().item()
            total += images.size(0)
    return perte_totale / total, bonnes_reponses / total


def tracer_courbes(historique, chemin_image):
    epochs = range(1, len(historique["perte_train"]) + 1)
    figure, (axe_perte, axe_acc) = plt.subplots(1, 2, figsize=(11, 4))

    axe_perte.plot(epochs, historique["perte_train"], marker="o", label="Entraînement")
    axe_perte.plot(epochs, historique["perte_val"], marker="o", label="Validation")
    axe_perte.set_title("Perte (loss)")
    axe_perte.set_xlabel("Epoch")
    axe_perte.legend()

    axe_acc.plot(epochs, historique["acc_train"], marker="o", label="Entraînement")
    axe_acc.plot(epochs, historique["acc_val"], marker="o", label="Validation")
    axe_acc.set_title("Accuracy")
    axe_acc.set_xlabel("Epoch")
    axe_acc.set_ylim(0, 1.05)
    axe_acc.legend()

    figure.tight_layout()
    figure.savefig(chemin_image, dpi=120)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Entraînement du modèle de billets FCFA")
    parser.add_argument("--donnees", default="data/train_val", help="dossier contenant <classe>/")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3, help="learning rate de la couche de sortie")
    parser.add_argument("--degeler", type=int, default=0,
                        help="nombre de derniers blocs de MobileNetV2 à ré-entraîner (0 = aucun)")
    parser.add_argument("--lr-blocs", type=float, default=1e-4,
                        help="learning rate (plus petit) des blocs dégelés")
    parser.add_argument("--sortie", default="models/modele_billets.pth")
    args = parser.parse_args()

    fixer_graine(GRAINE)

    # 1. Lecture des photos et répartition entraînement / validation
    echantillons = lister_images(args.donnees)
    if not echantillons:
        raise SystemExit(f"Aucune image trouvée dans {args.donnees}/<classe>/")
    etiquettes = [classe for _, classe in echantillons]
    print(f"{len(echantillons)} photos trouvées dans {args.donnees} :")
    for numero, nom in enumerate(CLASSES):
        print(f"  {nom:>5} F : {etiquettes.count(numero)} photos")

    echantillons_train, echantillons_val = train_test_split(
        echantillons, test_size=0.2, stratify=etiquettes, random_state=GRAINE)
    print(f"Entraînement : {len(echantillons_train)} photos | "
          f"Validation : {len(echantillons_val)} photos")

    chargeur_train = DataLoader(
        DatasetBillets(echantillons_train, transformation_entrainement),
        batch_size=args.batch, shuffle=True)
    chargeur_val = DataLoader(
        DatasetBillets(echantillons_val, transformation_evaluation),
        batch_size=args.batch, shuffle=False)

    # 2. Modèle, fonction de perte, optimiseur
    modele = creer_modele(pre_entraine=True, blocs_degeles=args.degeler)
    fonction_perte = nn.CrossEntropyLoss()
    # Deux groupes de paramètres : la couche de sortie (neuve) apprend vite,
    # les blocs dégelés (déjà bons sur ImageNet) sont seulement ajustés doucement.
    groupes = [{"params": modele.classifier.parameters(), "lr": args.lr}]
    if args.degeler > 0:
        blocs = [p for p in modele.features[-args.degeler:].parameters()]
        groupes.append({"params": blocs, "lr": args.lr_blocs})
    optimiseur = torch.optim.Adam(groupes)
    nb_entrainables = sum(p.numel() for p in modele.parameters() if p.requires_grad)
    print(f"Blocs dégelés : {args.degeler} | paramètres entraînés : {nb_entrainables}")

    # 3. Boucle d'entraînement
    Path(args.sortie).parent.mkdir(parents=True, exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    historique = {"perte_train": [], "acc_train": [], "perte_val": [], "acc_val": []}
    meilleure_perte_val = float("inf")
    debut = time.time()

    for epoch in range(1, args.epochs + 1):
        perte_train, acc_train = parcourir(modele, chargeur_train, fonction_perte, optimiseur)
        perte_val, acc_val = parcourir(modele, chargeur_val, fonction_perte)

        historique["perte_train"].append(perte_train)
        historique["acc_train"].append(acc_train)
        historique["perte_val"].append(perte_val)
        historique["acc_val"].append(acc_val)

        message = ""
        if perte_val < meilleure_perte_val:
            meilleure_perte_val = perte_val
            torch.save({
                "etat_modele": modele.state_dict(),
                "classes": CLASSES,
                "epoch": epoch,
                "blocs_degeles": args.degeler,
                "validation": [[str(chemin), classe] for chemin, classe in echantillons_val],
            }, args.sortie)
            message = "  <- meilleur modèle sauvegardé"

        print(f"Epoch {epoch:2d}/{args.epochs} | "
              f"train : perte {perte_train:.3f}, acc {acc_train:.0%} | "
              f"val : perte {perte_val:.3f}, acc {acc_val:.0%}{message}")

    # 4. Sauvegarde de l'historique et des courbes
    with open("results/historique_entrainement.json", "w", encoding="utf-8") as fichier:
        json.dump(historique, fichier, indent=2)
    tracer_courbes(historique, "results/courbes_apprentissage.png")

    print(f"\nTerminé en {time.time() - debut:.0f} s.")
    print(f"Modèle : {args.sortie} | Courbes : results/courbes_apprentissage.png")


if __name__ == "__main__":
    main()