# 🧠 main.py — Détection de visages, émotions et sexe en temps réel

Ce projet utilise **OpenCV**, **Dlib**, **Imutils** et des modèles **SVM/MLP** préentraînés pour :
- détecter les visages à partir d’un flux vidéo (caméra ou webcam),
- estimer l’**émotion** (souriant / sérieux),
- prédire le **sexe** (homme / femme),
- compter le **nombre de personnes distinctes** vues à l’écran.

---

## 📦 Installation

Clone ou télécharge ce projet, puis installe toutes les dépendances nécessaires à partir du fichier `requirements.txt` :

```bash
pip install -r requirements.txt
```

> ⚠️ **Remarques importantes :**
> - L’installation de `dlib` peut nécessiter un compilateur C++ (Visual Studio sur Windows, `build-essential` sur Linux).
> - Sous Linux, il peut être nécessaire d’installer certaines dépendances système :
>   ```bash
>   sudo apt-get install cmake build-essential libgtk-3-dev libboost-all-dev
>   ```

---

## 📁 Fichiers requis

Le script dépend de plusieurs fichiers de modèles préalablement entraînés :

| Fichier | Rôle |
|----------|------|
| `shape_predictor_68_face_landmarks.dat` | Modèle Dlib pour la détection des 68 points du visage. |
| `dlib_face_recognition_resnet_model_v1.dat` | Modèle ResNet de Dlib pour l’extraction du vecteur facial 128D. |
| `svm_model.joblib` | Modèle SVM entraîné pour la classification d’émotions. Contient `(svm, scaler)`. |
| `mlp_model.joblib` | Modèle MLP (réseau de neurones) entraîné pour la classification du sexe. Contient `(svm1, scaler1)`. |

> 💡 Place tous ces fichiers **dans le même répertoire** que `main.py`.

---

## ▶️ Exécution

Lance simplement le script avec :

```bash
python3 main.py
```

Une fenêtre s’ouvrira avec le flux vidéo de ta webcam :
- Les visages détectés seront entourés de rectangles verts.
- Le texte affichera :
  - L’émotion (`smiling` ou `serious`),
  - Le sexe (`Male` ou `Female`),
  - Le nombre de personnes uniques détectées.

Appuie sur **`q`** pour fermer la fenêtre.

---

## ⚙️ Paramètres ajustables

Tu peux modifier ces paramètres dans le code selon tes besoins :
- `distance_threshold` → seuil de similarité pour reconnaître un nouveau visage (`0.6` par défaut).
- `cap = cv.VideoCapture(0)` → change `0` par une URL RTSP ou un chemin vidéo si tu veux utiliser une autre source.

---

## 🧾 Structure du projet

```
📂 ton_projet/
├── main.py
├── requirements.txt
├── svm_model.joblib
├── mlp_model.joblib
├── shape_predictor_68_face_landmarks.dat
├── dlib_face_recognition_resnet_model_v1.dat
└── README.md
```

---

## 💡 Auteur

Projet développé par **Maoïse Icaré**  
Basé sur des modèles de reconnaissance faciale et de classification d’émotions utilisant **Dlib**, **Scikit-learn** et **OpenCV**.
