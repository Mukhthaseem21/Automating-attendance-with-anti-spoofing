from ultralytics import YOLO
import cv2
import cvzone
import math
import time

confidence = 0.8


cap = cv2.VideoCapture(0)
cap.set(3, 1280) 
cap.set(4, 720) 


model = YOLO('models/models/n_version_1_30.pt')


classNames = ["fake", "real"]


screen_width = 1280  
screen_height = 720  


cv2.namedWindow("Image", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Image", screen_width, screen_height)


font = cv2.FONT_HERSHEY_SIMPLEX
# Variables for calculating FPS
prev_time = 0

while True:
    
    success, img = cap.read()

    
    results = model(img, stream=True, verbose=False)

    for r in results:
        boxes = r.boxes
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            w, h = x2 - x1, y2 - y1

            
            conf = math.ceil((box.conf[0] * 100)) / 100
            cls = box.cls[0]

            
            name = classNames[int(cls)].upper()
            
            if conf > confidence:
                if name == "REAL":
                    # Draw green rectangle if real
                    color = (0, 255, 0)
                else:  
                    # Draw red rectangle if fake
                    color = (0, 0, 255)
                
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
               
                cv2.putText(img, f'{name} {int(conf*100)}%', (max(0, x1), max(35, y1)), font, 1, color, 2)

   
    current_time = time.time()
    fps = 1 / (current_time - prev_time)
    prev_time = current_time

    
    cv2.putText(img, "Frame Count: " + str(cap.get(cv2.CAP_PROP_POS_FRAMES)), (20, 50), font, 1, (0, 255, 0), 2)
    cv2.putText(img, "FPS: " + str(int(fps)), (20, 100), font, 1, (0, 255, 0), 2)

    
    cv2.imshow("Image", img)

    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()
