
"""
Real-time Facial Emotion Recognition — Webcam Demo
Yêu cầu: pip install torch torchvision timm opencv-python
Chạy: python webcam_demo.py
"""

import cv2
import torch
import torch.nn as nn
import timm
import numpy as np
import time

# ---- Config ----
EMOTIONS        = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
COLOR_MAP       = {'Angry': (0,0,255), 'Disgust': (128,0,128), 'Fear': (255,165,0),
                   'Happy': (0,255,255), 'Sad': (255,0,0), 'Surprise': (0,165,255),
                   'Neutral': (200,200,200)}
MODEL_PATH      = 'efficientnet_fer_best.pth'
IMG_SIZE        = 224
DETECT_EVERY_N  = 3      # chạy face detection mỗi N frame
DETECT_SCALE    = 0.5    # thu nhỏ ảnh khi detect để nhanh hơn

_mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3,1,1)
_std  = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3,1,1)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# ---- Load Model ----
def load_model(path):
    model = timm.create_model('efficientnet_b0', pretrained=False, num_classes=0)
    in_features = model.num_features
    model.classifier = nn.Sequential(
        nn.Linear(in_features, 512), nn.ReLU(), nn.Dropout(0.4),
        nn.Linear(512, 7)
    )
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.eval()
    return model.to(device)

# ---- Predict (dùng numpy thay PIL — nhanh hơn) ----
def predict_emotion(face_img, model):
    face_rgb     = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    face_resized = cv2.resize(face_rgb, (IMG_SIZE, IMG_SIZE))
    tensor = torch.from_numpy(face_resized).permute(2,0,1).float().div(255.0)
    tensor = (tensor - _mean) / _std
    tensor = tensor.unsqueeze(0).to(device)
    with torch.inference_mode():
        probs = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
    return EMOTIONS[probs.argmax()], probs.max(), probs

# ---- Draw UI ----
def draw_ui(frame, x, y, w, h, emotion, conf, probs):
    color = COLOR_MAP[emotion]

    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

    label = f'{emotion} {conf*100:.1f}%'
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.8, 1)
    cv2.rectangle(frame, (x, y-th-12), (x+tw+10, y), color, -1)
    cv2.putText(frame, label, (x+5, y-5),
                cv2.FONT_HERSHEY_DUPLEX, 0.8, (255,255,255), 1)

    bar_x, bar_y = frame.shape[1] - 220, 20
    cv2.rectangle(frame, (bar_x-10, bar_y-10),
                  (frame.shape[1]-5, bar_y + len(EMOTIONS)*28 + 5),
                  (30,30,30), -1)
    for i, (emo, prob) in enumerate(zip(EMOTIONS, probs)):
        by = bar_y + i * 28
        cv2.putText(frame, f'{emo[:3]}', (bar_x, by+16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220,220,220), 1)
        bar_w = int(prob * 130)
        cv2.rectangle(frame, (bar_x+38, by+3), (bar_x+38+bar_w, by+20), COLOR_MAP[emo], -1)
        cv2.putText(frame, f'{prob*100:.0f}%', (bar_x+175, by+16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220,220,220), 1)

# ---- Main Loop ----
def main():
    print('Loading model...')
    model        = load_model(MODEL_PATH)
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print('❌ Không thể mở webcam!')
        print('   macOS: Vào System Settings → Privacy & Security → Camera')
        print('   Bật quyền cho Terminal / iTerm2 / Cursor rồi chạy lại.')
        return

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)       # luôn lấy frame mới nhất, giảm delay
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print('✅ Webcam started! Press Q to quit.')

    cached_faces  = []
    cached_result = {}   # {(x,y,w,h): (emotion, conf, probs)}
    frame_idx     = 0
    t_prev        = time.time()

    while True:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.flip(frame, 1)

        # Face detection chỉ chạy mỗi DETECT_EVERY_N frame
        if frame_idx % DETECT_EVERY_N == 0:
            small  = cv2.resize(frame, (0,0), fx=DETECT_SCALE, fy=DETECT_SCALE)
            gray_s = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            dets   = face_cascade.detectMultiScale(gray_s, 1.1, 5, minSize=(30,30))
            if len(dets):
                cached_faces = [(int(x/DETECT_SCALE), int(y/DETECT_SCALE),
                                 int(w/DETECT_SCALE), int(h/DETECT_SCALE))
                                for (x,y,w,h) in dets]
            else:
                cached_faces = []
            # Chạy inference cho các face mới phát hiện
            new_result = {}
            for box in cached_faces:
                x, y, w, h = box
                roi = frame[y:y+h, x:x+w]
                if roi.size == 0: continue
                new_result[box] = predict_emotion(roi, model)
            cached_result = new_result

        # Vẽ kết quả từ cache
        for box, result in cached_result.items():
            x, y, w, h = box
            draw_ui(frame, x, y, w, h, *result)

        # FPS counter
        fps    = 1.0 / max(time.time() - t_prev, 1e-6)
        t_prev = time.time()
        cv2.putText(frame, f'FPS: {fps:.1f}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        cv2.putText(frame, 'Press Q to quit', (10, frame.shape[0]-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150,150,150), 1)

        cv2.imshow('Facial Emotion Recognition — Deep Learning Project', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break
        frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()
    print('Demo closed.')

if __name__ == '__main__':
    main()
