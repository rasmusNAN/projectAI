import cv2
import numpy as np
import tensorflow.keras as keras
from cvzone.HandTrackingModule import HandDetector
import time

detector = HandDetector()

wCam, hCam = 640, 480

cap = cv2.VideoCapture(0) # Number may be different, if there are multiple webcams.
cap.set(3, wCam)
cap.set(4, hCam)
pTime = 0


#model = keras.models.load_model('models/basic.keras') # Use the first model
model = keras.models.load_model('models/second.keras') # Use the second model
offset = 20
imgSize = 300


labels = ["Cmaj","Gmaj"]
while True:
    success, img = cap.read()
    imgout = img.copy()
    hands, img = detector.findHands(img)

    if hands:
        hand = hands[0]
        x,y,w,h = hand['bbox']

        imgWhite = np.ones((imgSize,imgSize,3), np.float32)*255
        imgcrop = img[y-offset:y+h+offset,x-offset:x+w+offset]

        imgCropShape = imgcrop.shape
        pred_class = "No hand"

        aspectRatio = h/w

        if aspectRatio > 1:
            k = imgSize/h
            wCal = int(k*w)
            imgResize = cv2.resize(imgcrop, (wCal, imgSize))
            imgResizeShape = imgResize.shape
            wGap = (imgSize-wCal)//2
            imgWhite[:, wGap:wCal+wGap] = imgResize
            imgWhite = np.expand_dims(imgWhite, axis=0)
            preds = model.predict(imgWhite, verbose=0)[0]
            pred_class = labels[np.argmax(preds)]
        else:
            k = imgSize / w
            hCal = int(k * h)
            imgResize = cv2.resize(imgcrop, (imgSize, hCal))
            imgResizeShape = imgResize.shape
            hGap = (imgSize - hCal) // 2
            imgWhite[hGap:hCal + hGap, :] = imgResize
            imgWhite = np.expand_dims(imgWhite, axis=0)
            preds = model.predict(imgWhite, verbose=0)[0]
            pred_class = labels[np.argmax(preds)]

        cv2.putText(imgout, pred_class,(x,y-20),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
        cv2.rectangle(imgout, (x-offset, y-offset), (x+w+offset, y+h+offset), (0, 255, 0), 2)
        # Uncomment to show the smaller images, that are used for the model.
        #cv2.imshow('imgCrop', imgcrop)
        #cv2.imshow('imgWhite', imgWhite)


    cTime = time.time()
    fps = 1 / (cTime - pTime)
    pTime = cTime
    # Uncomment to show FPS on img.
    #cv2.putText(imgout, "FPS:" + str(int(fps)), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow('img', imgout)
    key = cv2.waitKey(1)

    if key == ord('q'):
        cap.release()
        cv2.destroyAllWindows()