"""
Reconhecimento de letras e gestos comuns de Libras com MediaPipe HandLandmarker.

Base: hand_detection.py (HandLandmarker + webcam em modo espelho).

Como funciona
  1. Regras geométricas sobre os 21 landmarks (ângulos das articulações e
     distâncias normalizadas pelo tamanho da palma) -> letras estáticas.
  2. Trajetória temporal da mão -> gestos com movimento (J, Z, TCHAU, OI, NAO, SIM).
  3. (Opcional) KNN treinado com SEUS dados (tecla TAB para coletar) para
     corrigir as letras que as regras confundem (A/E/M/N/S/T principalmente).

Teclas
  q ........ sair            c ........ limpar texto
  ESPACO ... espaço          BACKSPACE  apagar último
  k ........ liga/desliga KNN
  TAB ...... entra/sai do modo de COLETA. No modo de coleta, faça o sinal e
             aperte a letra correspondente (a-z) para salvar uma amostra.
             Extras: 1=INDICADOR 2=MAO_ABERTA 3=FECHADO 4=ILY 5=JOINHA
             ESC sai do modo de coleta.
"""
import csv
import math
import os
import re
import time
from collections import Counter, deque

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = 'hand_landmarker.task'
DATASET_PATH = 'libras_dataset.csv'

# ---------------------------------------------------------------- limiares
# Ajuste na sua webcam/iluminação. Distâncias são relativas ao tamanho da palma
# (distância pulso -> base do dedo médio).
STRAIGHT_ANGLE = 155   # ângulo no PIP acima disso = dedo estendido
CURVED_ANGLE = 105     # entre CURVED e STRAIGHT = dedo curvado; abaixo = fechado
THUMB_OUT = 0.60       # distância ponta do polegar -> base do indicador
TOUCH = 0.38           # "encostou" (círculo do F/O, etc.)
KNN_K = 5
KNN_MAX_DIST = 2.0     # acima disso o KNN é ignorado e valem as regras
HOLD_SECONDS = 1.0     # tempo segurando um sinal para ele entrar no texto
WINDOW = 1.3           # janela (s) para analisar movimento
LATCH = 1.2            # tempo (s) que um gesto dinâmico fica na tela

# ---------------------------------------------------------------- cores (BGR)
PINK = (203, 192, 255)
DARK = (50, 20, 50)
GREY = (150, 150, 200)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
    (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]

FINGERS = {'I': (5, 6, 8), 'M': (9, 10, 12), 'R': (13, 14, 16), 'P': (17, 18, 20)}

DISPLAY = {
    'ILY': 'EU TE AMO',
    'JOINHA': 'JOINHA',
    'MAO_ABERTA': '(mao aberta)',
    'INDICADOR': '(indicador)',
    'FECHADO': '(punho)',
    '?': '?',
}
FIST_SHAPES = {'FECHADO', 'A', 'S', 'E', 'T', 'M', 'N'}
COLLECT_KEYS = {'1': 'INDICADOR', '2': 'MAO_ABERTA', '3': 'FECHADO',
                '4': 'ILY', '5': 'JOINHA'}


# ---------------------------------------------------------------- geometria
def dist(a, b):
    return float(np.linalg.norm(a - b))


def angle(a, b, c):
    """Ângulo (graus) no ponto b entre os segmentos b->a e b->c."""
    v1, v2 = a - b, c - b
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
    return math.degrees(math.acos(float(np.clip(cos, -1, 1))))


def to_points(hand_landmarks, w, h):
    # x e z em pixels (z do MediaPipe usa a escala de x), y em pixels
    return np.array([[l.x * w, l.y * h, l.z * w] for l in hand_landmarks],
                    dtype=np.float32)


def hand_orientation(p):
    """Direção do eixo pulso->dedo médio na imagem: up / down / side."""
    vx, vy = p[9][0] - p[0][0], p[9][1] - p[0][1]
    if abs(vy) >= abs(vx):
        return 'down' if vy > 0 else 'up'
    return 'side'


def finger_state(p, mcp, pip, tip):
    """E = estendido, B = curvado, X = fechado."""
    a = angle(p[mcp], p[pip], p[tip])
    if a >= STRAIGHT_ANGLE:
        return 'E'
    if a >= CURVED_ANGLE:
        return 'B'
    return 'X'


# ---------------------------------------------------------------- letras estáticas
def classify_static(p):
    """Retorna uma letra ('A'..'Z') ou um formato auxiliar ('INDICADOR',
    'MAO_ABERTA', 'FECHADO', 'ILY', 'JOINHA', '?')."""
    palm = dist(p[0], p[9]) + 1e-6
    d = lambda i, j: dist(p[i], p[j]) / palm
    st = {k: finger_state(p, *v) for k, v in FINGERS.items()}
    I, M, R, P = (st[k] == 'E' for k in 'IMRP')
    n_ext = int(I) + int(M) + int(R) + int(P)
    ori = hand_orientation(p)
    thumb_out = d(4, 5) > THUMB_OUT and angle(p[2], p[3], p[4]) > 140

    # F e O: polegar encosta na ponta do indicador
    if d(4, 8) < TOUCH:
        if M and R and P:
            return 'F'
        if n_ext == 0 and d(4, 12) < 0.6 and st['I'] != 'X' and st['M'] != 'X':
            return 'O'

    # D: indicador em pé, demais curvados tocando o polegar
    if I and not (M or R or P) and d(4, 12) < 0.5:
        return 'D'

    # só o indicador estendido: L, G, Q ou apontar
    if I and not (M or R or P):
        if ori == 'down':
            return 'Q'
        if ori == 'side':
            return 'G'
        return 'L' if thumb_out else 'INDICADOR'

    # mindinho: I, Y, "eu te amo"
    if I and P and not (M or R) and thumb_out:
        return 'ILY'
    if P and not (I or M or R):
        return 'Y' if thumb_out else 'I'

    # indicador + médio: R, K, P, H, U, V
    if I and M and not (R or P):
        axis = p[17] - p[5]
        axis = axis / (np.linalg.norm(axis) + 1e-6)
        if np.dot(p[8] - p[12], axis) > 0.05 * palm:   # dedos cruzados
            return 'R'
        if d(4, 10) < 0.45 or d(4, 11) < 0.40:          # polegar no dedo médio
            return 'P' if ori == 'down' else 'K'
        if d(8, 12) < 0.38:                              # dedos juntos
            return 'H' if ori == 'side' else 'U'
        return 'V'

    if I and M and R and not P:
        return 'W'

    if n_ext == 4:
        spread = (d(8, 12) + d(12, 16) + d(16, 20)) / 3
        return 'MAO_ABERTA' if (thumb_out or spread > 0.5) else 'B'

    # mão em "C"
    if all(s == 'B' for s in st.values()) and d(4, 12) >= 0.6:
        return 'C'

    # X: indicador em gancho
    if st['I'] == 'B' and not (M or R or P):
        return 'X'

    # família do punho: A, E, S, T, N, M, JOINHA
    if n_ext == 0:
        if sum(s == 'B' for s in st.values()) >= 3 and d(4, 12) < 0.6:
            return 'E'
        tv = p[4] - p[2]
        axis = p[9] - p[0]
        cos = np.dot(tv, axis) / (np.linalg.norm(tv) * np.linalg.norm(axis) + 1e-9)
        ang = math.degrees(math.acos(float(np.clip(cos, -1, 1))))
        thumb_up_img = (-tv[1]) > 0.7 * np.linalg.norm(tv[:2])
        if thumb_out and thumb_up_img and ang > 50:
            return 'JOINHA'
        proj = np.dot(p[4] - p[5], axis / (np.linalg.norm(axis) + 1e-6)) / palm
        if proj > 0.15 and d(4, 10) > 0.5:
            return 'A'
        refs = {'T': (p[6] + p[10]) / 2, 'S': p[10], 'N': p[14], 'M': p[18]}
        best = min(refs, key=lambda k: dist(p[4], refs[k]))
        if dist(p[4], refs[best]) / palm < 0.55:
            return best
        return 'FECHADO'

    return '?'


# ---------------------------------------------------------------- movimento
def count_reversals(values, min_amp):
    """Conta inversões de direção com histerese (min_amp evita ruído)."""
    if len(values) < 3:
        return 0
    last, direction, count = values[0], 0, 0
    for v in values[1:]:
        if direction == 0:
            if abs(v - last) >= min_amp:
                direction = 1 if v > last else -1
                last = v
        elif direction == 1:
            if v > last:
                last = v
            elif last - v >= min_amp:
                direction, count, last = -1, count + 1, v
        else:
            if v < last:
                last = v
            elif v - last >= min_amp:
                direction, count, last = 1, count + 1, v
    return count


def path_directions(path, palm, min_step=0.15):
    """Quantiza a trajetória em R/D/L/U (y da imagem cresce para baixo)."""
    pts = [path[0]]
    for q in path[1:]:
        if math.hypot(q[0] - pts[-1][0], q[1] - pts[-1][1]) > min_step * palm:
            pts.append(q)
    dirs = []
    for a, b in zip(pts, pts[1:]):
        ang = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
        if -45 <= ang < 45:
            c = 'R'
        elif 45 <= ang < 135:
            c = 'D'
        elif -135 <= ang < -45:
            c = 'U'
        else:
            c = 'L'
        if not dirs or dirs[-1] != c:
            dirs.append(c)
    return ''.join(dirs)


def extent(path, palm):
    xs = [q[0] for q in path]
    ys = [q[1] for q in path]
    return (max(xs) - min(xs)) / palm, (max(ys) - min(ys)) / palm


class HandTrack:
    """Histórico de uma mão (esquerda/direita) para suavização e movimento."""

    def __init__(self):
        self.shape_hist = deque(maxlen=8)
        self.traj = deque(maxlen=90)   # (t, pulso, ponta indicador, ponta mindinho, palma)
        self.latched = None            # (rótulo, validade)

    def push(self, t, p):
        self.traj.append((t, p[0][:2].copy(), p[8][:2].copy(), p[20][:2].copy(),
                          dist(p[0], p[9]) + 1e-6))


def detect_dynamic(shape, tr):
    if len(tr.traj) < 8:
        return None
    now = tr.traj[-1][0]
    rec = [s for s in tr.traj if now - s[0] <= WINDOW]
    if len(rec) < 8:
        return None
    palm = float(np.mean([s[4] for s in rec]))
    wx = [s[1][0] / palm for s in rec]
    wy = [s[1][1] / palm for s in rec]
    rx, ry = count_reversals(wx, 0.35), count_reversals(wy, 0.35)

    if shape == 'MAO_ABERTA' and rx >= 3:
        return 'TCHAU'
    if shape == 'I' and rx >= 3:
        return 'OI'
    if shape == 'INDICADOR' and rx >= 3:
        return 'NAO'
    if shape in FIST_SHAPES and ry >= 2:
        return 'SIM'

    if shape == 'I':   # J: mindinho desenha um J (desce e faz o gancho)
        path = [s[3] for s in rec]
        w, h = extent(path, palm)
        if h > 0.8 and re.search(r'D[LU]', path_directions(path, palm)):
            return 'J'
    if shape == 'INDICADOR':   # Z: indicador desenha um Z
        path = [s[2] for s in rec]
        w, h = extent(path, palm)
        if w > 0.8 and h > 0.4 and re.search(r'R[DL]+R', path_directions(path, palm)):
            return 'Z'
    return None


# ---------------------------------------------------------------- KNN opcional
def knn_features(p, side):
    q = (p - p[0]) / (dist(p[0], p[9]) + 1e-6)
    if side == 'Left':          # espelha a mão esquerda para o mesmo referencial
        q[:, 0] *= -1
    return q.flatten()


def load_dataset():
    X, y = [], []
    if os.path.exists(DATASET_PATH):
        with open(DATASET_PATH, newline='') as f:
            for row in csv.reader(f):
                if len(row) == 64:
                    y.append(row[0])
                    X.append(np.array(row[1:], dtype=np.float32))
    return (np.array(X) if X else np.empty((0, 63), np.float32)), y


def knn_predict(X, y, f, k=KNN_K):
    dists = np.linalg.norm(X - f, axis=1)
    idx = np.argsort(dists)[:k]
    label, _ = Counter(y[i] for i in idx).most_common(1)[0]
    return label, float(dists[idx].mean())


# ---------------------------------------------------------------- desenho
def draw_hand(image, p, color):
    pts = [(int(q[0]), int(q[1])) for q in p]
    for a, b in HAND_CONNECTIONS:
        cv2.line(image, pts[a], pts[b], GREY, 1)
    for pt in pts:
        cv2.circle(image, pt, 3, color, -1)


def draw_panel(image, line1, line2, text, hold_ratio, mode):
    h, w = image.shape[:2]
    cv2.rectangle(image, (20, 20), (520, 100), DARK, -1)
    cv2.rectangle(image, (20, 20), (520, 100), PINK, 2)
    cv2.putText(image, line1, (35, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.8, PINK, 2)
    cv2.putText(image, line2, (35, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREY, 1)
    cv2.rectangle(image, (20, h - 70), (w - 20, h - 20), DARK, -1)
    cv2.rectangle(image, (20, h - 70), (w - 20, h - 20), PINK, 2)
    cv2.putText(image, text[-45:] or 'texto...', (35, h - 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, PINK, 2)
    if hold_ratio > 0:
        cv2.rectangle(image, (20, h - 78), (20 + int((w - 40) * hold_ratio), h - 72),
                      PINK, -1)
    cv2.putText(image, mode, (w - 330, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, PINK, 1)


# ---------------------------------------------------------------- principal
def main():
    if not os.path.exists(MODEL_PATH):
        raise SystemExit(f'Arquivo {MODEL_PATH} não encontrado.')

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,   # usa tracking entre frames
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    detector = vision.HandLandmarker.create_from_options(options)
    cap = cv2.VideoCapture(0)

    X, y = load_dataset()
    use_knn = len(y) > 0
    collect = False
    tracks = {'Left': HandTrack(), 'Right': HandTrack()}
    text = ''
    hold = {'label': None, 'since': 0.0, 'added': False}
    last_ts = 0

    while cap.isOpened():
        ok, image = cap.read()
        if not ok:
            print('Não foi possível ler o frame da câmera.')
            break

        image = cv2.flip(image, 1)
        h, w = image.shape[:2]
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = max(int(time.time() * 1000), last_ts + 1)
        last_ts = ts
        result = detector.detect_for_video(mp_image, ts)
        now = time.time()

        seen, finals, first_feat = set(), [], None
        for i, lms in enumerate(result.hand_landmarks):
            side = result.handedness[i][0].category_name   # imagem já espelhada
            seen.add(side)
            tr = tracks[side]
            p = to_points(lms, w, h)

            shape = classify_static(p)
            feat = knn_features(p, side)
            if first_feat is None:
                first_feat = feat
            if use_knn and len(y) > 0:
                lab, dd = knn_predict(X, y, feat)
                if dd < KNN_MAX_DIST:
                    shape = lab

            tr.shape_hist.append(shape)
            stable = Counter(tr.shape_hist).most_common(1)[0][0]
            tr.push(now, p)

            if tr.latched and now < tr.latched[1]:
                dyn = tr.latched[0]
            else:
                dyn = detect_dynamic(stable, tr)
                if dyn:
                    tr.latched = (dyn, now + LATCH)
                    tr.traj.clear()
            final = dyn or DISPLAY.get(stable, stable)
            finals.append((side, final))

            draw_hand(image, p, PINK)
            x0, y0 = int(p[0][0]), int(p[0][1])
            cv2.putText(image, final, (x0 - 20, min(y0 + 35, h - 90)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, PINK, 2)

        for side in tracks:
            if side not in seen:
                tracks[side] = HandTrack()

        # segurar o mesmo sinal por HOLD_SECONDS adiciona ao texto
        current = finals[0][1] if finals else None
        if current and not current.startswith('(') and current != '?':
            if current != hold['label']:
                hold.update(label=current, since=now, added=False)
            ratio = min((now - hold['since']) / HOLD_SECONDS, 1.0)
            if ratio >= 1.0 and not hold['added']:
                text += current if len(current) == 1 else f' {current} '
                hold['added'] = True
        else:
            hold.update(label=None, added=False)
            ratio = 0.0

        if collect:
            line1, line2 = 'MODO COLETA', 'aperte a letra do sinal (a-z) | ESC sai'
        elif finals:
            line1 = ' + '.join(f for _, f in finals)
            line2 = 'segure ~1s para adicionar ao texto'
        else:
            line1, line2 = 'Mostre a mao...', f'amostras no KNN: {len(y)}'
        mode = f"KNN: {'ON' if use_knn else 'OFF'} | amostras: {len(y)}"
        draw_panel(image, line1, line2, text, ratio if not collect else 0, mode)
        cv2.imshow('Libras', image)

        key = cv2.waitKey(1) & 0xFF
        if key == 9:                                   # TAB
            collect = not collect
        elif collect:
            if key == 27:
                collect = False
            elif 32 <= key < 127 and first_feat is not None:
                ch = chr(key).upper()
                label = COLLECT_KEYS.get(ch) or (ch if ch.isalpha() else None)
                if label:
                    with open(DATASET_PATH, 'a', newline='') as f:
                        csv.writer(f).writerow([label] + [f'{v:.5f}' for v in first_feat])
                    X = np.vstack([X, first_feat[None, :]])
                    y.append(label)
                    print(f'amostra salva: {label} (total {len(y)})')
        else:
            if key == ord('q'):
                break
            elif key == ord('c'):
                text = ''
            elif key == 32:
                text += ' '
            elif key in (8, 127):
                text = text[:-1]
            elif key == ord('k'):
                use_knn = (not use_knn) and len(y) > 0

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
