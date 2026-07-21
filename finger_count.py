import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Setup
BaseOptions = python.BaseOptions
HandLandmarkerOptions = vision.HandLandmarkerOptions
HandLandmarker = vision.HandLandmarker

model_path = 'hand_landmarker.task'

base_options = BaseOptions(model_asset_path=model_path)
options = HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2,
    running_mode=vision.RunningMode.IMAGE
)

detector = HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

while True:
    _, img = cap.read()
    h, w, _ = img.shape
    
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    
    result = detector.detect(mp_image)
    
    if result.hand_landmarks:
        for hand_landmarks in result.hand_landmarks:
            fingers = 0
            
            # Thumb
            if hand_landmarks[4].x > hand_landmarks[3].x:
                fingers += 1
            
            # Fingers
            if hand_landmarks[8].y < hand_landmarks[6].y:
                fingers += 1
            if hand_landmarks[12].y < hand_landmarks[10].y:
                fingers += 1
            if hand_landmarks[16].y < hand_landmarks[14].y:
                fingers += 1
            if hand_landmarks[20].y < hand_landmarks[18].y:
                fingers += 1
            
            # Draw red squares on finger tips
            for idx in [4, 8, 12, 16, 20]:
                x = int(hand_landmarks[idx].x * w)
                y = int(hand_landmarks[idx].y * h)
                cv2.rectangle(img, (x-10, y-10), (x+10, y+10), (0, 0, 255), 2)
            
            # Display finger count
            cv2.putText(img, f"Fingers: {fingers}", (50, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)
    
    cv2.imshow("Camera", img)
    
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()