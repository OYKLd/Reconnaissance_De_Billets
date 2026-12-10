"""
Répartit les photos brutes de l'iPhone dans data/brut selon le protocole.

Protocole :
- les fonds de test (pagne, rebord, escalier, sol de la terrasse,
  surface gris foncé) ne servent qu'au test ;
- chaque photo va dans UN SEUL ensemble (vérifié avant toute copie) ;
- les photos en trop vont dans une réserve démo, jamais utilisée
  pour l'entraînement ni pour le score de test.

Entrée  : data/brut/import/ (photos originales IMG_XXXX.JPG)
Sortie  : data/brut/<ensemble>/<classe>/<face>/  et  data/brut/reserve_demo/<classe>/
"""
import shutil
import sys
from pathlib import Path

DOSSIER_IMPORT = Path("data/brut/import")
DOSSIER_BRUT = Path("data/brut")
EXTENSIONS_ACCEPTEES = {".jpg", ".jpeg", ".png", ".heic"}

# Numéros des photos IMG_XXXX, choisis à la main photo par photo.
REPARTITION = {
    "train_val": {
        "500": {
            "recto": "0421 0420 0410 0408 0407 0401 0400 0397 0396 0395 0439 0440 0446 0453",
            "verso": "0423 0419 0418 0409 0406 0402 0399 0398 0394 0393 0441 0447 0450 0454",
        },
        "1000": {
            "recto": "0272 0268 0261 0258 0254 0251 0250 0247 0246 0243",
            "verso": "0273 0271 0269 0260 0259 0255 0249 0248 0245 0244",
        },
        "2000": {
            "recto": "0428 0427 0426 0416 0415 0412 0389 0388 0385 0384 0437 0448 0451",
            "verso": "0429 0425 0417 0414 0413 0390 0387 0386 0382 0381 0438 0449 0452",
        },
        "5000": {
            "recto": "0364 0361 0358 0355 0353 0350 0345 0344 0343 0340",
            "verso": "0363 0360 0357 0356 0354 0351 0347 0346 0342 0341",
        },
        "10000": {
            "recto": "0319 0314 0312 0311 0309 0308 0305 0304 0301 0298",
            "verso": "0322 0318 0315 0313 0310 0307 0306 0303 0302 0300",
        },
    },
    "test": {
        "500": {
            "recto": "0404 0378 0375 0368 0435",
            "verso": "0377 0376 0367 0436 0370",
        },
        "1000": {
            "recto": "0275 0267 0264 0262 0257",
            "verso": "0274 0266 0265 0263 0256",
        },
        "2000": {
            "recto": "0392 0379 0373 0366 0372",
            "verso": "0391 0380 0374 0365 0371",
        },
        "5000": {
            "recto": "0349 0331 0329 0326 0323",
            "verso": "0348 0332 0328 0325 0324",
        },
        "10000": {
            "recto": "0294 0290 0288 0282 0280",
            "verso": "0293 0292 0287 0283 0281",
        },
    },
}

# Photos en trop, gardées pour répéter la démo de la soutenance.
RESERVE_DEMO = {
    "500": "0434 0431 0430 0444 0445",  # 0444-0445 : table grise = fond du test
    "2000": "0433 0432 0442 0443",  # 0442-0443 : table grise = fond du test
    "5000": "0336 0335 0330 0339 0338 0337 0334 0333 0327",
    "10000": "0295 0289 0285 0284 0279 0277 0296 0291 0286 0278 0276",
}


def toutes_les_destinations():
    """Donne chaque dossier de destination avec sa liste de numéros."""
    for ensemble, classes in REPARTITION.items():
        for classe, faces in classes.items():
            for face, numeros in faces.items():
                yield DOSSIER_BRUT / ensemble / classe / face, numeros.split()
    for classe, numeros in RESERVE_DEMO.items():
        yield DOSSIER_BRUT / "reserve_demo" / classe, numeros.split()


def verifier_aucun_doublon():
    """Une photo ne doit apparaître que dans un seul dossier (pas de fuite)."""
    deja_vu = {}
    doublons = []
    for destination, numeros in toutes_les_destinations():
        for numero in numeros:
            if numero in deja_vu:
                doublons.append((numero, deja_vu[numero], destination))
            deja_vu[numero] = destination
    return doublons


def indexer_import():
    """Associe chaque numéro (ex. '0388') au fichier importé correspondant."""
    index = {}
    for chemin in DOSSIER_IMPORT.rglob("*"):
        if not chemin.is_file():
            continue
        if chemin.suffix.lower() not in EXTENSIONS_ACCEPTEES:
            continue  # ignore les vidéos .MOV des Live Photos et les .AAE
        nom = chemin.stem.upper()
        numero = nom[4:8]
        if not nom.startswith("IMG_") or not numero.isdigit():
            continue  # ignore par exemple IMG_E0388 (copie retouchée)
        if numero in index:
            print(f"Attention : deux fichiers pour {numero}, je garde {index[numero].name}")
            continue
        index[numero] = chemin
    return index


def main():
    if not DOSSIER_IMPORT.is_dir():
        print(f"Erreur : le dossier {DOSSIER_IMPORT} n'existe pas.")
        sys.exit(1)

    doublons = verifier_aucun_doublon()
    if doublons:
        print("Erreur : photo(s) prévue(s) dans deux dossiers :")
        for numero, premier, second in doublons:
            print(f"  IMG_{numero} : {premier} ET {second}")
        sys.exit(1)

    index = indexer_import()
    destinations = list(toutes_les_destinations())

    manquantes = [n for _, numeros in destinations for n in numeros if n not in index]
    if manquantes:
        print(f"Erreur : {len(manquantes)} photo(s) introuvable(s) dans {DOSSIER_IMPORT} :")
        print("  " + " ".join(f"IMG_{n}" for n in manquantes))
        sys.exit(1)

    heic = [index[n].name for _, numeros in destinations for n in numeros
            if index[n].suffix.lower() == ".heic"]
    if heic:
        print(f"Erreur : {len(heic)} photo(s) en HEIC (ex. {heic[0]}).")
        print("Réimporte-les en JPEG (Réglages > Photos > Transférer sur Mac ou PC > Automatique).")
        sys.exit(1)

    total = 0
    for destination, numeros in destinations:
        destination.mkdir(parents=True, exist_ok=True)
        for numero in numeros:
            source = index[numero]
            shutil.copy2(source, destination / source.name)
        total += len(numeros)
        print(f"{str(destination):40s} {len(numeros):3d} photos")

    print(f"\nPhotos copiées : {total}")


if __name__ == "__main__":
    main()
