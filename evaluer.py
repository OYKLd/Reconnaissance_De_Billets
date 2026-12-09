# Évalue le modèle entraîné sur les photos de TEST (jamais vues à l'entraînement).
import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix)

from commun import CLASSES, charger_image, lister_images
from predire import CHEMIN_MODELE_DEFAUT, SEUIL_DEFAUT, charger_modele, formater_valeur, predire

NOMS_AFFICHES = [f"{formater_valeur(c)} F" for c in CLASSES]   
NUMEROS_CLASSES = list(range(len(CLASSES)))
DOSSIER_RESULTATS = Path("results")


def tracer_matrice(matrice, accuracy):
    figure, axe = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(matrice, display_labels=NOMS_AFFICHES).plot(
        ax=axe, cmap="Blues", colorbar=False)
    axe.set_xlabel("Classe prédite")
    axe.set_ylabel("Vraie classe")
    axe.set_title(f"Matrice de confusion (test) - accuracy {accuracy:.1%}")
    figure.tight_layout()
    figure.savefig(DOSSIER_RESULTATS / "matrice_confusion.png", dpi=120)
    plt.close(figure)


def tracer_erreurs(echantillons, indices_erreurs, vraies, predites, confiances, maximum=6):
    """Affiche jusqu'à 6 photos mal classées, des plus « sûres d'elles » aux moins sûres."""
    indices = indices_erreurs[:maximum]
    figure, axes = plt.subplots(1, len(indices), figsize=(4 * len(indices), 4.5), squeeze=False)
    for axe, i in zip(axes[0], indices):
        chemin = echantillons[i][0]
        axe.imshow(charger_image(chemin))
        axe.set_title(f"{chemin.name}\nVrai : {NOMS_AFFICHES[vraies[i]]}\n"
                      f"Prédit : {NOMS_AFFICHES[predites[i]]} ({confiances[i]:.0%})", fontsize=9)
        axe.axis("off")
    figure.tight_layout()
    figure.savefig(DOSSIER_RESULTATS / "erreurs.png", dpi=120)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Évaluation sur le jeu de test")
    parser.add_argument("--donnees", default="data/test")
    parser.add_argument("--modele", default=CHEMIN_MODELE_DEFAUT)
    parser.add_argument("--seuil", type=float, default=None)
    args = parser.parse_args()

    echantillons = lister_images(args.donnees)
    if not echantillons:
        sys.exit(f"Aucune image trouvée dans {args.donnees}/<classe>/")
    if not Path(args.modele).is_file():
        sys.exit(f"Modèle introuvable : {args.modele}")

    modele, seuil_enregistre = charger_modele(args.modele)
    if args.seuil is not None:
        seuil = args.seuil
    elif seuil_enregistre is not None:
        seuil = seuil_enregistre
    else:
        seuil = SEUIL_DEFAUT

    # 1. Prédiction de chaque photo, avec EXACTEMENT la fonction de predire.py
    vraies = [classe for _, classe in echantillons]
    probabilites = torch.stack([predire(modele, charger_image(chemin)) for chemin, _ in echantillons])
    confiances, predites = probabilites.max(dim=1)
    confiances, predites = confiances.tolist(), predites.tolist()

    # 2. Métriques brutes (classe la plus probable, sans seuil)
    accuracy = accuracy_score(vraies, predites)
    rapport_classes = classification_report(
        vraies, predites, labels=NUMEROS_CLASSES, target_names=NOMS_AFFICHES,
        digits=3, zero_division=0)
    matrice = confusion_matrix(vraies, predites, labels=NUMEROS_CLASSES)

    # 3. Comportement réel de l'application, avec le seuil
    acceptees = [i for i, c in enumerate(confiances) if c >= seuil]
    nb_rejets = len(echantillons) - len(acceptees)
    nb_acceptees_justes = sum(predites[i] == vraies[i] for i in acceptees)
    nb_acceptees_fausses = len(acceptees) - nb_acceptees_justes

    # 4. Rapport texte (affiché + enregistré)
    rapport = (
        f"Évaluation sur {len(echantillons)} photos de test ({args.donnees})\n"
        f"Modèle : {args.modele}\n\n"
        f"=== Sans seuil (classe la plus probable) ===\n"
        f"Accuracy : {accuracy:.1%} ({sum(p == v for p, v in zip(predites, vraies))}"
        f"/{len(echantillons)} bonnes réponses)\n\n"
        f"{rapport_classes}\n"
        f"Matrice de confusion (lignes = vraie classe, colonnes = classe prédite) :\n"
        f"{NOMS_AFFICHES}\n{matrice}\n\n"
        f"=== Avec le seuil de confiance ({seuil:.0%}) ===\n"
        f"Valeur affichée et juste  : {nb_acceptees_justes}\n"
        f"Valeur affichée mais FAUSSE : {nb_acceptees_fausses}\n"
        f"« Reprends la photo »     : {nb_rejets}\n"
    )
    print(rapport)
    DOSSIER_RESULTATS.mkdir(exist_ok=True)
    (DOSSIER_RESULTATS / "rapport_test.txt").write_text(rapport, encoding="utf-8")

    # 5. Détail de chaque photo (pour retrouver et analyser les erreurs)
    with open(DOSSIER_RESULTATS / "predictions_test.csv", "w", newline="", encoding="utf-8") as fichier:
        ecrivain = csv.writer(fichier, delimiter=";")
        ecrivain.writerow(["fichier", "vraie_classe", "classe_predite", "confiance", "correct", "decision"])
        for i, (chemin, _) in enumerate(echantillons):
            decision = "affichée" if confiances[i] >= seuil else "Reprends la photo"
            ecrivain.writerow([chemin.as_posix(), CLASSES[vraies[i]], CLASSES[predites[i]],
                               f"{confiances[i]:.3f}", predites[i] == vraies[i], decision])

    # 6. Graphiques
    tracer_matrice(matrice, accuracy)
    indices_erreurs = sorted((i for i in range(len(echantillons)) if predites[i] != vraies[i]),
                             key=lambda i: confiances[i], reverse=True)
    if indices_erreurs:
        tracer_erreurs(echantillons, indices_erreurs, vraies, predites, confiances)
        print(f"{len(indices_erreurs)} erreur(s) : voir results/erreurs.png et results/predictions_test.csv")
    else:
        print("Aucune erreur de classification sur ce jeu.")
    print("Résultats enregistrés dans results/")


if __name__ == "__main__":
    main()