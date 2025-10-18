import numpy as np
import cv2 as cv
import imutils
from imutils import face_utils
import dlib
import time
import joblib


# --- Préparation des modèles ---
FACIAL_LANDMARKS_IDXS = {
    "mouth": (48, 68),
    "right_eyebrow": (17, 22),
    "left_eyebrow": (22, 27),
    "right_eye": (36, 42),
    "left_eye": (42, 48),
    "nose": (27, 35),
    "jaw": (0, 17),
}

loaded_svm1 = joblib.load("svm_model.joblib")
svm, scaler = loaded_svm1

loaded_svm2 = joblib.load("mlp_model.joblib")
svm1, scaler1 = loaded_svm2

detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
face_rec_model = dlib.face_recognition_model_v1(
    "dlib_face_recognition_resnet_model_v1.dat"
)

# --- Suivi des personnes ---
known_faces = []  # liste de vecteurs 128D
personnes = []  # liste des [sourire, sexe, ID]
nb_of_persons = 0
distance_threshold = 0.6  # seuil pour considérer un visage comme "nouveau"
json_file = "personnes.json"

# --- Capture vidéo ---
cap = cv.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera")
    exit()

time.sleep(2.0)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Can't receive frame (stream end?). Exiting ...")
        break

    frame = imutils.resize(frame, width=500)
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    rects = detector(gray, 0)

    if len(rects) > 0:
        text = "{} face(s) found".format(len(rects))
        cv.putText(frame, text, (10, 20), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    for rect in rects:
        shape = predictor(gray, rect)
        shape_np = face_utils.shape_to_np(shape)

        # --- Extraire le vecteur facial 128D ---
        face_descriptor = np.array(
            face_rec_model.compute_face_descriptor(frame, shape)
        ).reshape(1, -1)

        # --- Vérifier si le visage est déjà connu ---
        is_new_face = False
        if len(known_faces) == 0:
            known_faces.append(face_descriptor)
            nb_of_persons += 1
            is_new_face = True
        else:
            distances = [np.linalg.norm(face_descriptor - f) for f in known_faces]
            min_dist = np.min(distances)
            if min_dist > distance_threshold:
                known_faces.append(face_descriptor)
                nb_of_persons += 1
                is_new_face = True

        # --- Emotion ---
        landmarks = shape_np.flatten().reshape(1, -1)
        landmarks_scaled0 = scaler.transform(landmarks)
        landmarks_scaled1 = scaler1.transform(landmarks)

        emotion = svm.predict(landmarks_scaled0)[
            0
        ]  # 0=smiling, 1=serious dans ton modèle ?
        # Inversion si besoin
        smile_value = 1 if emotion == 0 else 0  # 1 = smiling, 0 = serious
        smile_text = "smiling" if smile_value == 1 else "serious"

        # --- Sexe ---
        sex = svm1.predict(landmarks_scaled1)[0]  # 0=male, 1=female
        sex_value = 1 if sex == 1 else 0  # 1 = femme, 0 = homme
        sex_text = "Female" if sex_value == 1 else "Male"

        # --- Affichage à l’écran ---
        cv.putText(
            frame, smile_text, (10, 40), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2
        )
        cv.putText(
            frame, sex_text, (10, 60), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2
        )
        cv.putText(
            frame,
            f"Unique persons: {nb_of_persons}",
            (10, 80),
            cv.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            2,
        )

        # --- Si nouveau visage, on l’ajoute au JSON ---
        if is_new_face:
            person_data = [smile_value, sex_value, str(nb_of_persons)]
            personnes.append(person_data)

            # Sauvegarde JSON
            with open(json_file, "w", encoding="utf-8") as f:
                json.dump({"personnes": personnes}, f, indent=4, ensure_ascii=False)
            print(f"🆕 Nouvelle personne enregistrée : {person_data}")

        # --- Dessiner le rectangle du visage ---
        (bX, bY, bW, bH) = face_utils.rect_to_bb(rect)
        cv.rectangle(frame, (bX, bY), (bX + bW, bY + bH), (0, 255, 0), 1)

    cv.imshow("frame", frame)
    if cv.waitKey(1) == ord("q"):
        break

cap.release()
cv.destroyAllWindows()

# --- Sauvegarde finale ---
with open(json_file, "w", encoding="utf-8") as f:
    json.dump({"personnes": personnes}, f, indent=4, ensure_ascii=False)

print(f"✅ Fichier JSON final enregistré : {json_file}")
