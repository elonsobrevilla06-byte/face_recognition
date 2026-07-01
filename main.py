import cv2
from simple_facerec import SimpleFacerec

# 1. Initialize your custom face recognition class
sfr = SimpleFacerec()
sfr.load_encoding_images("images/")

# 2. Setup camera
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, img = cap.read()

    if not ret:
        print("Camera disconnected or failed to read the frame!")
        break

    # 3. Detect known faces using your SimpleFacerec class
    # This replaces the face_cascade.detectMultiScale
    face_locations, face_names = sfr.detect_known_faces(img)

    # 4. Loop through the results and draw on the frame
    for face_loc, name in zip(face_locations, face_names):
        y1, x2, y2, x1 = face_loc
        
        # Draw the rectangle
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 3)
        
        # Display the name
        cv2.putText(img, name, (x1, y1 - 10), cv2.FONT_HERSHEY_DUPLEX, 1, (255, 0, 0), 2)

    cv2.imshow('img', img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()