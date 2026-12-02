import cv2
import numpy as np

from openCV.轮廓检测.作业 import phone

face = cv2.imread('../边缘检测/face.png', cv2.IMREAD_GRAYSCALE)
face = cv2.resize(face, None, fx=0.5, fy=0.5)

cv2.imshow('face', face)
cv2.waitKey(0)
face_down_1 = cv2.pyrDown(face)
cv2.imshow('down_1', face_down_1)
cv2.waitKey(0)
face_down_2 = cv2.pyrDown(face_down_1)
cv2.imshow('down_2', face_down_2)
cv2.waitKey(0)

face_up_1 = cv2.pyrUp(face)
cv2.imshow('up_1', face_up_1)
cv2.waitKey(0)
face_up_2 = cv2.pyrUp(face_up_1)
cv2.imshow('up_2', face_up_2)
cv2.waitKey(0)
face_down_1_up = cv2.pyrUp(face_down_1)
face_down_2_up = cv2.pyrUp(face_down_2)

cv2.imshow('down_1_up', face_down_1_up)
cv2.imshow('down_2_up', face_down_2_up)
cv2.waitKey(0)

L0 = face - face_down_1_up
L1 = face_down_1 - face_down_2_up

fuyuan = face_down_1_up +L0
cv2.imshow('L0', L0)
cv2.imshow('L1', L1)
cv2.waitKey(0)
cv2.imshow('fuyuan', fuyuan)
cv2.waitKey(0)







