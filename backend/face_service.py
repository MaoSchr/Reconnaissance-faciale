import io
import json
import numpy as np
import cv2 as cv
from imutils import face_utils
import dlib
import joblib

# Load models (expect files to be next to repository root)
FACIAL_LANDMARKS_IDXS = {
    "mouth": (48, 68),
    "right_eyebrow": (17, 22),
    "left_eyebrow": (22, 27),
    "right_eye": (36, 42),
    "left_eye": (42, 48),
    "nose": (27, 35),
    "jaw": (0, 17),
}

MODEL_DIR = "./"

_models_loaded = False
svm = scaler = svm1 = scaler1 = None
detector = None
predictor = None
face_rec_model = None

# Keep simple in-memory known faces tracker for session (reset on restart)
known_faces = []
personnes = []
nb_of_persons = 0
distance_threshold = 0.6


def load_models():
    """Load heavy models on first use. Raises helpful errors if files or packages are missing."""
    global _models_loaded, svm, scaler, svm1, scaler1, detector, predictor, face_rec_model
    if _models_loaded:
        return

    # Load sklearn models
    try:
        loaded_svm1 = joblib.load(MODEL_DIR + "svm_model.joblib")
        svm, scaler = loaded_svm1
        loaded_svm2 = joblib.load(MODEL_DIR + "mlp_model.joblib")
        svm1, scaler1 = loaded_svm2
    except Exception as e:
        raise RuntimeError(f"Error loading sklearn/joblib models: {e}") from e

    # Load dlib detectors / predictors
    try:
        detector = dlib.get_frontal_face_detector()
        predictor = dlib.shape_predictor(MODEL_DIR + "shape_predictor_68_face_landmarks.dat")
        face_rec_model = dlib.face_recognition_model_v1(MODEL_DIR + "dlib_face_recognition_resnet_model_v1.dat")
    except Exception as e:
        raise RuntimeError(f"Error loading dlib models: {e}") from e

    _models_loaded = True


def read_image_from_bytes(data: bytes):
    arr = np.frombuffer(data, np.uint8)
    img = cv.imdecode(arr, cv.IMREAD_COLOR)
    return img


def process_image_bytes(image_bytes: bytes):
    """Process an image (bytes) and return list of detected people as dicts
    Each person: {"smile": 0/1, "sex": 0/1, "id": str}
    """
    global known_faces, personnes, nb_of_persons

    # ensure models are loaded (lazy)
    load_models()

    frame = read_image_from_bytes(image_bytes)
    if frame is None:
        raise ValueError("Cannot decode image")

    frame = cv.resize(frame, (500, int(frame.shape[0] * 500 / frame.shape[1])))
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    rects = detector(gray, 0)

    results = []

    for rect in rects:
        shape = predictor(gray, rect)
        shape_np = face_utils.shape_to_np(shape)

        face_descriptor = np.array(face_rec_model.compute_face_descriptor(frame, shape)).reshape(1, -1)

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

        landmarks = shape_np.flatten().reshape(1, -1)
        landmarks_scaled0 = scaler.transform(landmarks)
        landmarks_scaled1 = scaler1.transform(landmarks)

        emotion = svm.predict(landmarks_scaled0)[0]
        smile_value = 1 if emotion == 0 else 0

        sex = svm1.predict(landmarks_scaled1)[0]
        sex_value = 1 if sex == 1 else 0

        person_id = str(nb_of_persons if is_new_face else (nb_of_persons))

        person_data = {"smile": int(smile_value), "sex": int(sex_value), "id": person_id}
        results.append(person_data)

        if is_new_face:
            personnes.append([int(smile_value), int(sex_value), person_id])
            # optional: save to personnes.json
            try:
                with open("personnes.json", "w", encoding="utf-8") as f:
                    json.dump({"personnes": personnes}, f, indent=4, ensure_ascii=False)
            except Exception:
                pass

    return {"count": len(results), "persons": results}
