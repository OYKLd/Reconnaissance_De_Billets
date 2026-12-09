import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from commun import charger_image
from predire import CHEMIN_MODELE_DEFAUT, charger_modele, predire

SEUILS_TESTES = [round(0.30 + 0.05 * i, 2) for i in range(14)]   
PLANCHER_DEFAUT = 0.60   


def tracer_compromis(resultats, nb_photos, seuil_choisi, chemin_image):
    """Courbes : % de valeurs justes, fausses et de « Reprends la photo » selon le seuil."""
    seuils = [r[0] for r in resultats]
    figure, axe = plt.subplots(figsize=(7, 4))
    axe.plot(seuils, [r[1] / nb_photos for r in resultats], marker="o", label="Valeur affichée juste")
    axe.plot(seuils, [r[2] / nb_photos for r in resultats], marker="o", label="Valeur affichée FAUSSE")
    axe.plot(seuils, [r[3] / nb_photos for r in resultats], marker="o", label="« Reprends la photo »")
    axe.axvline(seuil_choisi, color="grey", linestyle="--", label=f"Seuil choisi : {seuil_choisi:.0%}")
    axe.set_xlabel("Seuil de confiance")
    axe.set_ylabel("Part des photos de validation")
    axe.set_ylim(-0.05, 1.05)
    axe.set_title("Choix du seuil sur la validation")
    axe.legend()
    figure.tight_layout()
    figure.savefig(chemin_image, dpi=120)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Choix du seuil de confiance sur la validation")
    parser.add_argument("--modele", default=CHEMIN_MODELE_DEFAUT)
    parser.add_argument("--plancher", type=float, default=PLANCHER_DEFAUT)
    args = parser.parse_args()

    if not Path(args.modele).is_file():
        sys.exit(f"Modèle introuvable : {args.modele}. Lancez d'abord : python entrainer.py")

    sauvegarde = torch.load(args.modele, map_location="cpu", weights_only=True)
    validation = sauvegarde["validation"]
    modele, _ = charger_modele(args.modele)

    # 1. Prédiction sur chaque photo de validation (même fonction que predire.py)
    vraies, predites, confiances = [], [], []
    for chemin, classe in validation:
        probabilites = predire(modele, charger_image(chemin))
        confiance, indice = probabilites.max(dim=0)
        vraies.append(classe)
        predites.append(indice.item())
        confiances.append(confiance.item())

    nb_photos = len(validation)
    bonnes = sum(p == v for p, v in zip(predites, vraies))
    print(f"Validation : {nb_photos} photos | accuracy sans seuil : {bonnes / nb_photos:.0%}\n")

    # 2. Test de chaque seuil
    print(" Seuil | Justes | Fausses | Reprends la photo")
    resultats = []
    for seuil in SEUILS_TESTES:
        acceptees = [i for i in range(nb_photos) if confiances[i] >= seuil]
        fausses = sum(predites[i] != vraies[i] for i in acceptees)
        justes = len(acceptees) - fausses
        rejets = nb_photos - len(acceptees)
        resultats.append((seuil, justes, fausses, rejets))
        print(f"  {seuil:.2f} | {justes:6d} | {fausses:7d} | {rejets:6d}")

    # 3. Application de la règle
    seuils_sans_erreur = [seuil for seuil, _, fausses, _ in resultats if fausses == 0]
    if seuils_sans_erreur:
        seuil_choisi = max(min(seuils_sans_erreur), args.plancher)
    else:
        seuil_choisi = max(SEUILS_TESTES)
        print("\nAttention : même à 95 %, des valeurs fausses passent sur la validation.")
    print(f"\nSeuil choisi : {seuil_choisi:.0%} "
          f"(plus bas seuil sans valeur fausse, plancher {args.plancher:.0%})")

    # 4. Enregistrement dans le modèle + graphique
    sauvegarde["seuil"] = seuil_choisi
    torch.save(sauvegarde, args.modele)
    Path("results").mkdir(exist_ok=True)
    tracer_compromis(resultats, nb_photos, seuil_choisi, "results/choix_seuil.png")
    print(f"Seuil enregistré dans {args.modele} | Graphique : results/choix_seuil.png")


if __name__ == "__main__":
    main()