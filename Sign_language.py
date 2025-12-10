
import cv2                   # Pour la capture vidéo et l’affichage
import math                  # Pour les fonctions mathématiques
import numpy as np           # Pour les calculs vectoriels et matriciels
from collections import deque
import mediapipe as mp       # Pour la détection des mains et des articulations

# -------------------------
# Paramètres ajustables ("TUNABLES")
# -------------------------
ANGLE_STRAIGHT_DEG = 165        # Angle minimum (en degrés) pour considérer un doigt comme "tendu"
LOVE_DIST_FACTOR   = 0.23       # Rapport entre la largeur de la paume et la distance pouce-index pour le geste "Korean Love"
STABLE_FRAMES      = 6          # Nombre d’images consécutives nécessaires pour valider un geste
CONF_DET = 0.85                 # Confiance minimale pour la détection initiale
CONF_TRK = 0.85                 # Confiance minimale pour le suivi du mouvement

# -------------------------
# Initialisation de MediaPipe
# -------------------------
mp_hands = mp.solutions.hands                  # Module de détection des mains
mp_draw  = mp.solutions.drawing_utils          # Outils de dessin
mp_style = mp.solutions.drawing_styles         # Styles de dessin par défaut

# Création de l’objet de détection de mains
hands = mp_hands.Hands(
    max_num_hands=2,                           # Nombre maximum de mains détectées
    min_detection_confidence=CONF_DET,         # Seuil de confiance pour la détection
    min_tracking_confidence=CONF_TRK           # Seuil de confiance pour le suivi
)

# -------------------------
# Fonctions géométriques de base
# -------------------------

# Crée un vecteur 3D entre deux points
def vec(a, b):
    return np.array([b.x - a.x, b.y - a.y, b.z - a.z], dtype=np.float32)

# Calcule l’angle (en degrés) au point central b entre les points a, b et c
def angle_deg(a, b, c):
    v1, v2 = vec(b, a), vec(b, c)
    n1 = np.linalg.norm(v1); n2 = np.linalg.norm(v2)
    if n1 == 0 or n2 == 0:
        return 0.0
    cosang = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    return math.degrees(math.acos(cosang))

# Calcule la distance euclidienne entre deux points normalisés
def dist_norm(a, b):
      return math.sqrt((a.x - b.x)**2 + (a.y - b.y)**2 + (a.z - b.z)**2)

# Calcule la largeur de la paume (entre les articulations MCP de l’index et de l’auriculaire)
def palm_width(lm):
    return dist_norm(lm[5], lm[17]) + 1e-6

# -------------------------
# Détermination de l’état des doigts (plié / tendu)
# -------------------------
# Index des repères MediaPipe pour chaque doigt
FINGERS = {
    "thumb":  [1, 2, 3, 4],     # Pouce
    "index":  [5, 6, 7, 8],     # Index
    "middle": [9, 10, 11, 12],  # Majeur
    "ring":   [13, 14, 15, 16], # Annulaire
    "pinky":  [17, 18, 19, 20]  # Auriculaire
}

ORDER = ["thumb", "index", "middle", "ring", "pinky"]  # Ordre logique des doigts

# Détermine si un doigt est tendu en fonction des angles entre ses articulations
def is_finger_straight(lm, chain):
    if chain is FINGERS["thumb"]:
        # Pour le pouce : on vérifie l’angle IP (entre MCP, IP et TIP)
        ang_ip = angle_deg(lm[2], lm[3], lm[4])
        return ang_ip >= ANGLE_STRAIGHT_DEG
    else:
        mcp, pip, dip, tip = chain
        ang_pip = angle_deg(lm[mcp], lm[pip], lm[dip])
        ang_dip = angle_deg(lm[pip], lm[dip], lm[tip])
        return (ang_pip >= ANGLE_STRAIGHT_DEG) and (ang_dip >= ANGLE_STRAIGHT_DEG)

# Retourne une liste binaire indiquant si chaque doigt est tendu (1) ou non (0)
def finger_states(lm):
    states = []
    for name in ORDER:
        states.append(1 if is_finger_straight(lm, FINGERS[name]) else 0)
    return states

# -------------------------
# Règles de reconnaissance des gestes
# -------------------------

# Détermine si le pouce pointe vers le haut ou vers le bas
def thumb_direction_up_down(lm, handedness_label):
    tip = lm[4]; mcp = lm[2]
    dy = tip.y - mcp.y
    pw = palm_width(lm)
    up   = dy < -0.15 * pw
    down = dy >  0.15 * pw
    return up, down

# Détection du geste "Korean Love" : pouce et index rapprochés, autres doigts pliés
def is_korean_love(lm):
    pw = palm_width(lm)
    thumb_tip = lm[4]; index_tip = lm[8]
    d = dist_norm(thumb_tip, index_tip)
    others_folded = (
        not is_finger_straight(lm, FINGERS["middle"]) and
        not is_finger_straight(lm, FINGERS["ring"]) and
        not is_finger_straight(lm, FINGERS["pinky"])
    )
    return (d < LOVE_DIST_FACTOR * pw) and others_folded

# Classification d’un seul main selon les positions des doigts
def classify_single_hand(lm, handedness_label):
    states = finger_states(lm)
    s = sum(states)
    thumb_up, thumb_down = thumb_direction_up_down(lm, handedness_label)

    # Pouce levé
    if states == [1, 0, 0, 0, 0]:
        if thumb_up:
            return "Good", states
        if thumb_down:
            return "Bad", states

    # Geste "Pointer" (seulement l’index tendu)
    if states == [0, 1, 0, 0, 0]:
        return "Point", states

    # Poing fermé
    if s == 0:
        return "Run", states

    # Geste du cœur coréen
    if is_korean_love(lm):
        return "Korean Love", states

    # Main ouverte
    if s == 5:
        return "Open", states

    return "Unknown", states

# Combine les gestes des deux mains pour détecter des gestes à deux mains (comme "Stop")
def classify_two_hands(per_hand):
    labels = [lab for lab, _ in per_hand]
    sums = [sum(st) for _, st in per_hand]

    # Geste "Stop" si les deux mains sont ouvertes
    if len(per_hand) == 2:
        if labels[0] == "Open" and labels[1] == "Open" and (sums[0] == 5 and sums[1] == 5):
            return "Stop", 10

    # Sinon, priorité à certains gestes
    priority = ["Korean Love", "Good", "Bad", "Point", "Run", "Open"]
    for p in priority:
        if p in labels:
            return p, sum(sums)

    total = sum(sums) if sums else 0
    return "Unknown", total

# -------------------------
# Système de stabilité (évite les gestes parasites)
# -------------------------
prev_label = "Unknown"
stable_label = "Unknown"
count_same = 0

def update_stable(label_now):
    global prev_label, stable_label, count_same
    if label_now == prev_label:
        count_same += 1
    else:
        prev_label = label_now
        count_same = 1
    if count_same >= STABLE_FRAMES:
        stable_label = label_now
    return stable_label

# -------------------------
# Boucle principale de capture vidéo
# -------------------------
cap = cv2.VideoCapture(0)  # Ouvre la caméra
cv2.namedWindow("Gesture Recognition", cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty("Gesture Recognition", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

while True:
    ok, frame = cap.read()   # Lit une image depuis la webcam
    if not ok:
        break

    frame = cv2.flip(frame, 1)   # Effet miroir
    h, w, _ = frame.shape        # Dimensions de l’image
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # Conversion en RGB pour MediaPipe
    res = hands.process(rgb)     # Analyse de la main

    per_hand = []
    total_fingers = 0

    if res.multi_hand_landmarks:
        handed_labels = []
        if res.multi_handedness:
            for hnd in res.multi_handedness:
                handed_labels.append(hnd.classification[0].label)  # "Left" ou "Right"

        for i, lmset in enumerate(res.multi_hand_landmarks):
            label_lr = handed_labels[i] if i < len(handed_labels) else "Unknown"
            # Dessin des repères MediaPipe
            mp_draw.draw_landmarks(
                frame, lmset, mp_hands.HAND_CONNECTIONS,
                mp_style.get_default_hand_landmarks_style(),
                mp_style.get_default_hand_connections_style()
            )
            # Classification du geste
            lbl, states = classify_single_hand(lmset.landmark, label_lr)
            per_hand.append((lbl, states))
            total_fingers += sum(states)

    # Classification finale (1 ou 2 mains)
    final_label, tf = classify_two_hands(per_hand)
    final_label = update_stable(final_label)
    import pyttsx3

# Initialisation TTS (une seule fois)
    engine = pyttsx3.init()
    engine.setProperty('rate', 150)  # vitesse de parole
    engine.setProperty('volume', 2.0)  # volume

# Dictionnaire pour éviter les répétitions rapides
    last_spoken = ""

# Dans la boucle principale, après la détection et stabilité
    if final_label != "Unknown" and final_label != last_spoken:
        engine.say(final_label)  # dit le mot détecté
        engine.runAndWait()      # exécute la parole
        last_spoken = final_label

  



    # Affichage à l’écran
    cv2.putText(frame, f"Gesture: {final_label}", (40, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 4)
    cv2.putText(frame, f"Fingers: {tf}", (40, 170),
                cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 0), 4)
    cv2.putText(frame, "ESC to quit", (40, h - 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2)

    cv2.imshow("Gesture Recognition", frame)  # Affiche la fenêtre vidéo
    if cv2.waitKey(1) & 0xFF == 27:  # Touche ESC pour quitter
        break

# Libère les ressources
cap.release()
cv2.destroyAllWindows()
