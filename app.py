# Page web (bonus) : reconnaissance d'un billet FCFA.
# Lancement : streamlit run app.py
# Toute la logique vient de predire.py / commun.py : même prétraitement, même modèle, même seuil.
from pathlib import Path

import streamlit as st
from PIL import UnidentifiedImageError

from commun import CLASSES, charger_image
from predire import CHEMIN_MODELE_DEFAUT, SEUIL_DEFAUT, charger_modele, formater_valeur, predire

st.set_page_config(page_title="Billets FCFA", page_icon="💵")


@st.cache_resource  # le modèle est chargé une seule fois, pas à chaque photo
def obtenir_modele():
    modele, seuil = charger_modele(CHEMIN_MODELE_DEFAUT)
    return modele, (seuil if seuil is not None else SEUIL_DEFAUT)


st.title("Reconnaissance de billets FCFA")
st.write("Billets BCEAO reconnus : 500, 1 000, 2 000, 5 000 et 10 000 F (recto ou verso).")

if not Path(CHEMIN_MODELE_DEFAUT).is_file():
    st.error(f"Modèle « {CHEMIN_MODELE_DEFAUT} » introuvable. Lancez d'abord : python entrainer.py")
    st.stop()

modele, seuil = obtenir_modele()

source = st.radio("Source de la photo", ["Envoyer un fichier", "Prendre une photo"], horizontal=True)
if source == "Envoyer un fichier":
    fichier = st.file_uploader("Photo du billet", type=["jpg", "jpeg", "png"])
else:
    fichier = st.camera_input("Photo du billet")

if fichier is not None:
    try:
        image = charger_image(fichier)  # même fonction que predire.py (rotation EXIF + RGB)
    except (UnidentifiedImageError, OSError):
        st.error("Ce fichier n'est pas une image lisible (formats acceptés : JPG, PNG).")
        st.stop()

    st.image(image)

    probabilites = predire(modele, image)
    confiance, indice = probabilites.max(dim=0)
    confiance = confiance.item()
    classe_predite = CLASSES[indice.item()]

    if confiance >= seuil:
        st.success(f"Billet de **{formater_valeur(classe_predite)} FCFA** (confiance : {confiance:.0%})")
    else:
        st.warning(f"**Reprends la photo** (confiance trop faible : {confiance:.0%})")

    with st.expander("Détails : score de chaque billet"):
        for nom, proba in zip(CLASSES, probabilites.tolist()):
            st.write(f"{formater_valeur(nom)} F")
            st.progress(proba, text=f"{proba:.1%}")
        st.caption(f"Seuil de confiance : {seuil:.0%} (choisi sur la validation). "
                   "En dessous, l'application préfère demander une nouvelle photo.")

st.caption("Limites : modèle entraîné sur un seul billet par valeur ; "
           "sur une photo très différente de l'entraînement, la confiance peut rester élevée à tort.")
