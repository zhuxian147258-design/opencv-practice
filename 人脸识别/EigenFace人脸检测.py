import cv2
import numpy as np

images=[ ]  # 读取训练图像，注意：图片大小需要一致
a=cv2.imread('hg1.png',  0)
a=cv2.resize(a,  (120,180))
b=cv2.imread('hg2.png',  0)
b=cv2.resize(b,  (120,180))
c=cv2.imread('pyy1.png',  0)
c=cv2.resize(c,  (120,180))
d=cv2.imread('pyy2.png', 0)
d=cv2.resize(d,  (120,180))
images.append(a)
images.append(b)
images.append(c)
images.append(d)

labels=[0,0,1,1]
pre_image=cv2.imread('hg.png',  0)
pre_image=cv2.resize(pre_image,  (120,180))

# 创建Eigenfaces人脸识别器
cv2.face.EigenFaceRecognizer_create(num_components=None, threshold=None)
# 作用:创建一个EigenFace的人脸特征识别器
# num_components: 在PCA中要保留的分量个数。当然，该参数值通常要根据输入数据来具体确定。
# 并没有一定取值。一般程序中，取80即可（降维成多少个特征）
# threshold: 进行人脸识别所采用的阈值
recognizer = cv2.face.EigenFaceRecognizer_create(threshold=5000)  # threshold=5000  4000

# 使用训练数据(images和labels)来训练识别器
# 函数FaceRecognizer.train()返回的训练集和测试集生成的实例模型。该函数的语法格式为
# None = cv2.faceFaceRecognizer.train(src, labels)
# 参数的含义如下:
# src: 训练图像，用来学习的人脸图像
# labels: 标签，人脸图像对应的标签。
recognizer.train(images, np.array(labels))

# 对预测图像(pre_image)进行人脸识别预测
# confidence: 大小介于0到20000，只要低于5000都被认为是可靠的结果。
label, confidence = recognizer.predict(pre_image)

dic={0:'hg',1:'pyy',-1:'-1'}
print('这人是:', dic[label])
print('置信度为:', confidence)

aa=cv2.putText(cv2.imread('hg.png').copy(), dic[label],  (10,30), cv2.FONT_HERSHEY_SIMPLEX,
    0.9, (0,0,255), 2)
cv2.imshow( 'xx', aa)
cv2.waitKey(0)