import argparse
import csv
import hashlib
import shutil
import sys
from itertools import combinations
from pathlib import Path

from PIL import UnidentifiedImageError

from commun import CLASSES, EXTENSIONS_IMAGES, charger_image

ENSEMBLES = {"train_val": 10, "test": 5}   
FACES = ["recto", "verso"]
TAILLE_MAX = 1024          
SEUIL_SIMILARITE = 5       
SOURCE_PHOTOS = "Photo personnelle (iPhone)"


def empreinte_fichier(chemin):
    """Empreinte MD5 : identique uniquement si les fichiers sont identiques octet par octet."""
    return hashlib.md5(chemin.read_bytes()).hexdigest()


def empreinte_visuelle(image):
    """Average hash : image réduite à 8x8 en gris, chaque pixel comparé à la moyenne."""
    pixels = list(image.convert("L").resize((8, 8)).tobytes())
    moyenne = sum(pixels) / len(pixels)
    return [pixel > moyenne for pixel in pixels]


def nb_differences(empreinte1, empreinte2):
    return sum(a != b for a, b in zip(empreinte1, empreinte2))


def inventorier(source):
    """Parcourt data/brut, vérifie chaque photo, calcule ses empreintes."""
    photos, problemes = [], []
    for ensemble in ENSEMBLES:
        for classe in CLASSES:
            for face in FACES:
                dossier = source / ensemble / classe / face
                if not dossier.is_dir():
                    continue
                for chemin in sorted(dossier.iterdir()):
                    extension = chemin.suffix.lower()
                    if not chemin.is_file():
                        continue
                    if extension in {".heic", ".heif"}:
                        problemes.append(f"{chemin} : format HEIC non pris en charge "
                                         "(réglez l'iPhone sur « Le plus compatible »)")
                        continue
                    if extension not in EXTENSIONS_IMAGES:
                        continue   
                    try:
                        image = charger_image(chemin)
                    except (UnidentifiedImageError, OSError):
                        problemes.append(f"{chemin} : image illisible")
                        continue
                    photos.append({
                        "chemin": chemin, "ensemble": ensemble, "classe": classe, "face": face,
                        "md5": empreinte_fichier(chemin),
                        "visuelle": empreinte_visuelle(image),
                        "taille": f"{image.width}x{image.height}",
                    })
    return photos, problemes


def afficher_inventaire(photos):
    print("Inventaire (photos trouvées / attendues) :")
    for ensemble, attendu in ENSEMBLES.items():
        for classe in CLASSES:
            comptes = [sum(1 for p in photos if (p["ensemble"], p["classe"], p["face"])
                           == (ensemble, classe, face)) for face in FACES]
            alerte = "" if comptes == [attendu, attendu] else "   <- à vérifier"
            print(f"  {ensemble:9} {classe:>5} F : recto {comptes[0]:2d}/{attendu}, "
                  f"verso {comptes[1]:2d}/{attendu}{alerte}")


def chercher_doublons(photos):
    print("\nRecherche de doublons :")
    nb_alertes = 0
    for photo1, photo2 in combinations(photos, 2):
        if photo1["md5"] == photo2["md5"]:
            type_doublon = "IDENTIQUES"
        elif nb_differences(photo1["visuelle"], photo2["visuelle"]) <= SEUIL_SIMILARITE:
            type_doublon = "quasi identiques"
        else:
            continue
        fuite = ("   !!! FUITE POSSIBLE : une photo en train_val, l'autre en test"
                 if photo1["ensemble"] != photo2["ensemble"] else "")
        print(f"  {type_doublon} : {photo1['chemin']}  <->  {photo2['chemin']}{fuite}")
        nb_alertes += 1
    if nb_alertes == 0:
        print("  Aucun doublon détecté.")
    return nb_alertes


def copier_photos(photos, destination):
    """Crée les copies réduites et renommées, et renvoie les lignes de provenance."""
    for ensemble in ENSEMBLES:
        shutil.rmtree(destination / ensemble, ignore_errors=True)

    lignes_provenance, compteurs = [], {}
    for photo in photos:
        cle = (photo["ensemble"], photo["classe"], photo["face"])
        compteurs[cle] = compteurs.get(cle, 0) + 1
        nouveau_nom = f"{photo['classe']}_{photo['face']}_{compteurs[cle]:02d}.jpg"
        dossier = destination / photo["ensemble"] / photo["classe"]
        dossier.mkdir(parents=True, exist_ok=True)

        image = charger_image(photo["chemin"])          
        image.thumbnail((TAILLE_MAX, TAILLE_MAX))       
        image.save(dossier / nouveau_nom, "JPEG", quality=90)   

        lignes_provenance.append([
            f"{photo['ensemble']}/{photo['classe']}/{nouveau_nom}", photo["ensemble"],
            photo["classe"], photo["face"], photo["chemin"].name, photo["taille"], SOURCE_PHOTOS])
    return lignes_provenance


def main():
    parser = argparse.ArgumentParser(description="Vérification et préparation des photos")
    parser.add_argument("--source", default="data/brut")
    parser.add_argument("--destination", default="data")
    args = parser.parse_args()
    source, destination = Path(args.source), Path(args.destination)

    photos, problemes = inventorier(source)
    afficher_inventaire(photos)

    if problemes:
        print("\nProblèmes à corriger avant de continuer :")
        for probleme in problemes:
            print(f"  {probleme}")
        sys.exit(1)

    nb_alertes = chercher_doublons(photos)

    lignes = copier_photos(photos, destination)
    with open(destination / "provenance.csv", "w", newline="", encoding="utf-8") as fichier:
        ecrivain = csv.writer(fichier, delimiter=";")
        ecrivain.writerow(["fichier", "ensemble", "classe", "face",
                           "fichier_original", "taille_originale", "source"])
        ecrivain.writerows(lignes)

    print(f"\n{len(lignes)} photos copiées dans {destination}/train_val et {destination}/test")
    print(f"Provenance : {destination / 'provenance.csv'}")
    if nb_alertes:
        print(f"\n⚠ {nb_alertes} alerte(s) de doublon : regardez les photos concernées, supprimez "
              "les vrais doublons de data/brut, puis relancez le script.")


if __name__ == "__main__":
    main()