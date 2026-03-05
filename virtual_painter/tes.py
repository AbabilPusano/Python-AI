# pip install opencv-python mediapipe numpy keyboard

import cv2
import mediapipe as mp
import numpy as np
import keyboard
import math
import os
import time

def is_hand_open(hand_landmarks):
    open_fingers = 0
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]
    wrist = hand_landmarks.landmark[0]
    
    for tip, pip in zip(tips, pips):
        tip_dist = math.hypot(hand_landmarks.landmark[tip].x - wrist.x, hand_landmarks.landmark[tip].y - wrist.y)
        pip_dist = math.hypot(hand_landmarks.landmark[pip].x - wrist.x, hand_landmarks.landmark[pip].y - wrist.y)
        if tip_dist > pip_dist:
            open_fingers += 1
            
    return open_fingers >= 3

def main():
    vid = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    vid.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    vid.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils

    hands = mp_hands.Hands(
        max_num_hands=1,
        model_complexity=1, 
        min_detection_confidence=0.5, 
        min_tracking_confidence=0.5
    )

    arr = []
    cur = []
    draw = False
    eraser_mode = False
    sx = None
    sy = None

    landmark_style = mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=1, circle_radius=2)
    connection_style = mp_drawing.DrawingSpec(color=(29, 62, 73), thickness=2)

    os.makedirs("images", exist_ok=True)
    in_box = False
    box_x1, box_y1, box_x2, box_y2 = 20, 20, 180, 180

    while vid.isOpened():
        success, img = vid.read()
        if not success:
            break

        # Horizontal flip
        img = cv2.flip(img, 1)
        h, w, c = img.shape

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        res = hands.process(img_rgb)

        # Background effect
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (2, 6, 10), -1)
        img = cv2.addWeighted(overlay, 0.85, img, 0.15, 0)

        if keyboard.is_pressed('z'):
            eraser_mode = True
        if keyboard.is_pressed('a'):
            eraser_mode = False

        shift = keyboard.is_pressed('shift')
        if keyboard.is_pressed('space'):
            arr = []

        cv2.rectangle(img, (box_x1, box_y1), (box_x2, box_y2), (0, 255, 0), 2)
        cv2.putText(img, "SAVE", (60, 110), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

        # Draw line data
        for path in arr:
            if len(path) >= 2:
                pts = np.array([[p['x'], p['y']] for p in path], np.int32)
                pts = pts.reshape((-1, 1, 2))
                
                cv2.polylines(img, [pts], False, (29, 62, 73), 15, cv2.LINE_AA)
                cv2.polylines(img, [pts], False, (97, 208, 245), 6, cv2.LINE_AA)

        if res.multi_hand_landmarks and len(res.multi_hand_landmarks) > 0:
            lm = res.multi_hand_landmarks[0]
            
            state_text = "Terbuka" if is_hand_open(lm) else "Tertutup"
            cv2.putText(img, state_text, (200, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0) if state_text == "Terbuka" else (0, 0, 255), 3, cv2.LINE_AA)
            
            all_in_box = True
            for lmk in lm.landmark:
                cx, cy = int(lmk.x * w), int(lmk.y * h)
                if not (box_x1 <= cx <= box_x2 and box_y1 <= cy <= box_y2):
                    all_in_box = False
                    break
            
            if all_in_box and not in_box:
                black_bg = np.zeros((h, w, 3), dtype=np.uint8)
                for path in arr:
                    if len(path) >= 2:
                        pts = np.array([[p['x'], p['y']] for p in path], np.int32)
                        pts = pts.reshape((-1, 1, 2))
                        cv2.polylines(black_bg, [pts], False, (29, 62, 73), 15, cv2.LINE_AA)
                        cv2.polylines(black_bg, [pts], False, (97, 208, 245), 6, cv2.LINE_AA)
                filename = os.path.join("images", f"drawing_{int(time.time()*1000)}.png")
                cv2.imwrite(filename, black_bg)
                in_box = True
                cv2.rectangle(img, (box_x1, box_y1), (box_x2, box_y2), (0, 255, 255), cv2.FILLED)
            elif not all_in_box:
                in_box = False
                
            if eraser_mode:
                l_style = mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=1, circle_radius=2)
                c_style = mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2)
                mp_drawing.draw_landmarks(img, lm, mp_hands.HAND_CONNECTIONS, l_style, c_style)
            else:
                mp_drawing.draw_landmarks(img, lm, mp_hands.HAND_CONNECTIONS, landmark_style, connection_style)

            ind = lm.landmark[8]
            rx = ind.x * w
            ry = ind.y * h

            if sx is None:
                sx = rx
                sy = ry
            else:
                sx += (rx - sx) * 0.45
                sy += (ry - sy) * 0.45

            cursor_layer = img.copy()
            if eraser_mode:
                cv2.circle(cursor_layer, (int(sx), int(sy)), 30, (255, 0, 0), -1)
                img = cv2.addWeighted(cursor_layer, 0.6, img, 0.4, 0)
                if shift:
                    new_arr = []
                    for path in arr:
                        new_path = []
                        for p in path:
                            dist = np.hypot(p['x'] - sx, p['y'] - sy)
                            if dist > 30:
                                new_path.append(p)
                            else:
                                if len(new_path) >= 2:
                                    new_arr.append(new_path)
                                new_path = []
                        if len(new_path) >= 2:
                            new_arr.append(new_path)
                    arr = new_arr
                    draw = False
                else:
                    draw = False
            else:
                if shift:
                    cv2.circle(cursor_layer, (int(sx), int(sy)), 6, (255, 255, 255), -1)
                    img = cv2.addWeighted(cursor_layer, 1.0, img, 0.0, 0)
                else:
                    cv2.circle(cursor_layer, (int(sx), int(sy)), 6, (97, 208, 245), -1)
                    img = cv2.addWeighted(cursor_layer, 0.4, img, 0.6, 0)

            if not eraser_mode and shift:
                if not draw:
                    draw = True
                    cur = []
                    arr.append(cur)
                cur.append({'x': sx, 'y': sy})
            else:
                draw = False
        else:
            draw = False
            sx = None

        cv2.imshow('Ramadan Pen', img)

        if cv2.waitKey(1) & 0xFF == 27: # Esc key to quit
            break

    vid.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()