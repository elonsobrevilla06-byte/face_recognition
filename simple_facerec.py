import face_recognition
import cv2
import os
import glob

class SimpleFacerec:
    def __init__(self):
        self.known_face_encodings = []
        self.known_face_names = []

    def load_encoding_images(self, images_path):
        # Load images from folder
        images_path = glob.glob(os.path.join(images_path, "*.*"))
        for img_path in images_path:
            img = cv2.imread(img_path)
            rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Encode
            img_encoding = face_recognition.face_encodings(rgb_img)[0]
            
            # Store
            self.known_face_encodings.append(img_encoding)
            self.known_face_names.append(os.path.splitext(os.path.basename(img_path))[0])

    def detect_known_faces(self, frame):
        # Resize for faster processing
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
        
        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

        face_names = []
        for face_encoding in face_encodings:
            matches = face_recognition.compare_faces(self.known_face_encodings, face_encoding)
            name = "Unknown"
            if True in matches:
                first_match_index = matches.index(True)
                name = self.known_face_names[first_match_index]
            face_names.append(name)
            
        # Adjust locations back to original size (multiply by 4 because of 0.25 resize)
        face_locations = [(int(y1*4), int(x2*4), int(y2*4), int(x1*4)) for (y1, x2, y2, x1) in face_locations]
        return face_locations, face_names


# img = cv2.imread("MESSI.jpg")
# rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
# img_encoding = face_recognition.face_encodings(rgb_img)[0]


# img2 = cv2.imread("images/ronaldo.jpg")
# rgb_img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)
# img_encoding2 = face_recognition.face_encodings(rgb_img2)[0]

# img3 = cv2.imread("images/mpabbe.jpg")
# rgb_img3 = cv2.cvtColor(img3, cv2.COLOR_BGR2RGB)
# img_encoding3 = face_recognition.face_encodings(rgb_img3)[0]

# img4 = cv2.imread("images/ronaldo2.jpg")
# rgb_img4 = cv2.cvtColor(img4, cv2.COLOR_BGR2RGB)
# img_encoding4 = face_recognition.face_encodings(rgb_img4)[0]


# result = face_recognition.compare_faces([img_encoding, img_encoding3, img_encoding4 ], img_encoding2)

# print("Result: ", result)

# cv2.imshow("Img", img)
# cv2.imshow("Img 2", img2)
# cv2.waitKey(0)
