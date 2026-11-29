import os
import time
from collections import deque

import cv2
import numpy as np
import tensorflow as tf

# ---------- config ----------
# acha o modelo na mesma pasta do script, de onde rodar
MODELO_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fer2013_model.keras")
CLASSES = ['angry', 'happy', 'neutral', 'sad', 'surprise']  # ordem alfabetica = ordem do treino
IMG_SIZE = 48
CAM_INDEX = 0
MARGEM = 0.10          # % extra em volta do box do haar (ajusta olhando o recorte)
MIN_FACE = 80          # tamanho minimo da face em px
JANELA = 8             # qtd de frames p/ media movel das probs
DIST_MAX = 80          # px p/ associar face atual c/ track anterior
TTL = 15               # frames sem ver o track ate descartar
INTERP = cv2.INTER_AREA  # compara c/ cv2.INTER_LINEAR no experimento
USAR_CLAHE = False     # modelo foi treinado sem clahe, qnd ligar tem q avaliar
USAR_BLUR = False      # gaussiano 3x3 antes do resize


# ---------- etapas do pipeline ----------
def recortar(gray, box, margem):
    x, y, w, h = box
    mx, my = int(w * margem), int(h * margem)
    x0, y0 = max(x - mx, 0), max(y - my, 0)
    x1, y1 = min(x + w + mx, gray.shape[1]), min(y + h + my, gray.shape[0])
    return gray[y0:y1, x0:x1]


def preprocessar(face, clahe, usar_clahe, usar_blur):
    if usar_clahe:
        face = clahe.apply(face)
    if usar_blur:
        face = cv2.GaussianBlur(face, (3, 3), 0)
    face = cv2.resize(face, (IMG_SIZE, IMG_SIZE), interpolation=INTERP)
    return face.astype("float32") / 255.0  # mesma normalizacao do treino


def carregar_cascade():
    # o opencv nao abre o xml se o caminho tem acento (ex: C:\Users\Joao...),
    # entao o python le o arquivo e passa o conteudo direto p/ memoria
    nome = "haarcascade_frontalface_default.xml"
    caminho = os.path.join(cv2.data.haarcascades, nome)
    with open(caminho, "rb") as f:
        xml = f.read().decode("utf-8")
    fs = cv2.FileStorage(xml, cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
    cascade = cv2.CascadeClassifier()
    if not cascade.read(fs.getFirstTopLevelNode()):
        raise SystemExit("nao carregou o haar cascade: " + caminho)
    return cascade


class Tracker:
    """associa cada face ao track mais proximo p/ a media movel nao misturar pessoas"""

    def __init__(self):
        self.tracks = {}
        self.prox_id = 0

    def atualizar(self, boxes, probs):
        usados = set()
        saida = []
        for box, p in zip(boxes, probs):
            cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
            melhor, dmin = None, DIST_MAX
            for tid, t in self.tracks.items():
                if tid in usados:
                    continue
                d = np.hypot(cx - t["c"][0], cy - t["c"][1])
                if d < dmin:
                    melhor, dmin = tid, d
            if melhor is None:
                melhor = self.prox_id
                self.prox_id += 1
                self.tracks[melhor] = {"hist": deque(maxlen=JANELA)}
            t = self.tracks[melhor]
            t["c"] = (cx, cy)
            t["ttl"] = TTL
            t["hist"].append(p)
            usados.add(melhor)
            saida.append(np.mean(t["hist"], axis=0))
        for tid in list(self.tracks):
            if tid not in usados:
                self.tracks[tid]["ttl"] -= 1
                if self.tracks[tid]["ttl"] <= 0:
                    del self.tracks[tid]
        return saida


# ---------- desenho ----------
def desenhar_barras(frame, probs):
    for i, (nome, p) in enumerate(zip(CLASSES, probs)):
        y = 30 + i * 22
        cv2.putText(frame, nome, (10, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.rectangle(frame, (90, y), (90 + int(p * 150), y + 14), (0, 200, 0), -1)


def main():
    model = tf.keras.models.load_model(MODELO_PATH)
    cascade = carregar_cascade()
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))

    # no windows o dshow abre a webcam mais rapido e com menos erro
    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        raise SystemExit("nao abriu a webcam, testa outro CAM_INDEX (1, 2...)")

    tracker = Tracker()
    usar_clahe, usar_blur = USAR_CLAHE, USAR_BLUR
    fps, t_ant = 0.0, time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # espelha p/ ficar natural na demo
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        boxes = cascade.detectMultiScale(gray, 1.1, 5, minSize=(MIN_FACE, MIN_FACE))
        boxes = [tuple(b) for b in boxes]

        if boxes:
            batch = np.stack([
                preprocessar(recortar(gray, b, MARGEM), clahe, usar_clahe, usar_blur)
                for b in boxes
            ])[..., None]
            probs = model(batch, training=False).numpy()  # 1 chamada p/ todas as faces
        else:
            probs = np.zeros((0, len(CLASSES)))

        medias = tracker.atualizar(boxes, probs)

        for (x, y, w, h), p in zip(boxes, medias):
            idx = int(np.argmax(p))
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"{CLASSES[idx]} {p[idx]:.2f}", (x, max(y - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        if boxes:  # barras da maior face
            maior = int(np.argmax([b[2] * b[3] for b in boxes]))
            desenhar_barras(frame, medias[maior])

        agora = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(agora - t_ant, 1e-6))
        t_ant = agora
        hud = f"FPS {fps:.1f} | clahe {'on' if usar_clahe else 'off'} (c) | blur {'on' if usar_blur else 'off'} (g) | q sai"
        cv2.putText(frame, hud, (10, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        cv2.imshow("expressoes faciais", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == ord('q'):
            break
        elif k == ord('c'):
            usar_clahe = not usar_clahe
        elif k == ord('g'):
            usar_blur = not usar_blur

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()