import cv2

face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

# img = cv2.imread("test.png")
# 0 if you want to use camera '.mp4' when  you want to use videos
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, img = cap.read()


    if not ret:
        print("camer disconnected or failed to read the frame!")
        break
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5)

    for (x,y,w,h) in faces:
        cv2.rectangle(img, (x,y), (x+w, y+h),  (255,0,0), 3)


    cv2.imshow('img', img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break