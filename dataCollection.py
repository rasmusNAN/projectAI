import cv2
import numpy as np
from cvzone.HandTrackingModule import HandDetector
import math
import time

cap = cv2.VideoCapture(0)

detector = HandDetector()
offset = 20
imgSize = 300

folder = "data/C"
counter = 0

while True:
    success, img = cap.read()
    hands, img = detector.findHands(img)

    if hands:
        hand = hands[0]
        x,y,w,h = hand['bbox']

        imgWhite = np.ones((imgSize,imgSize,3), np.uint8)*255
        imgcrop = img[y-offset:y+h+offset,x-offset:x+w+offset]

        imgCropShape = imgcrop.shape


        aspectRatio = h/w

        if aspectRatio > 1:
            k = imgSize/h
            wCal = math.ceil(k*w)
            imgResize = cv2.resize(imgcrop, (wCal, imgSize))
            imgResizeShape = imgResize.shape
            wGap = (imgSize-wCal)//2
            imgWhite[:, wGap:wCal+wGap] = imgResize
        else:
            k = imgSize/w
            hCal = math.ceil(k*h)
            imgResize = cv2.resize(imgcrop, (imgSize, hCal))
            imgResizeShape = imgResize.shape
            hGap = math.ceil((imgSize-hCal)/2)
            imgWhite[hGap:hCal+hGap, :] = imgResize

        cv2.imshow('imgCrop', imgcrop)
        cv2.imshow('imgWhite', imgWhite)
    cv2.imshow('img',img)
    key = cv2.waitKey(1)

    if key == ord('c'):
        counter += 1
        cv2.imwrite(f'data/c/image_{time.time()}.jpg', imgWhite)
        print(counter)
    if key == ord('g'):
        counter += 1
        cv2.imwrite(f'data/g/image_{time.time()}.jpg', imgWhite)
        print(counter)
    if key == ord('q'):
        cap.release()
        cv2.destroyAllWindows()