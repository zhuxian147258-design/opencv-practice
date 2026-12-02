import cv2
def cv_show(name,img):
    cv2.imshow(name, img)
    cv2.waitKey(0)

src1 = cv2.imread("src1.BMP")
cv_show("src1",src1)
model = cv2.imread("model.BMP")
cv_show("model",model)

sift = cv2.SIFT_create()

kp1, des1 = sift.detectAndCompute(src1,None)
kp2, des2 = sift.detectAndCompute(model,None)

flann = cv2.FlannBasedMatcher()
matches = flann.knnMatch(des1,des2,k=2)

good = []
alist= []
for m,n in matches:
    if m.distance < 0.4*n.distance:
        alist.append((m.queryIdx,m.trainIdx))
        good.append((m,n))

for i,j in alist:
    x, y = kp1[i].pt
    m, n = kp2[j].pt
    cv2.circle(src1,(int(x),int(y)),3,(0,0,255),-1)
    cv2.circle(model,(int(m),int(n)),3,(0,0,255),-1)

cv_show("Marked src1",src1)
cv_show("Marked model",model)

matched_image = cv2.drawMatchesKnn(src1, kp1, model, kp2, good,None,flags=cv2.DRAW_MATCHES_FLAGS_NOT_DRAW_SINGLE_POINTS)
cv_show("Marked Points",matched_image)