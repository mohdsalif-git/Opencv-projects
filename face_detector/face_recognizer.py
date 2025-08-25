import cv2 as cv

cam = cv.VideoCapture(0)

if not cam.isOpened():
    exit()

face_cascade = cv.CascadeClassifier('haar_cascade.xml')
eye_cascade = cv.CascadeClassifier('cascade_eye_detector.xml')

while True:

    ret, frame = cam.read()

    if not ret :
        print("Not read cam file")

    flip_cam = cv.flip(frame,1)
    gray_cam = cv.cvtColor(flip_cam,cv.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray_cam,scaleFactor=1.1,minNeighbors=8)
    
    for (x,y,w,h) in faces:

        cv.circle(flip_cam,(x+100,y+100),100,(0,255,0),2)
        roi_gray  = gray_cam[y:y+h,x:x+h]
        roi_color =flip_cam[y:y+h, x:x+w]

        eyes = eye_cascade.detectMultiScale(roi_gray,scaleFactor=1.1,minNeighbors=8)
        for (ex,ey,ew,eh) in eyes:
            cv.circle(roi_color,(ex+20,ey+20),20,255,2)
            # cv.rectangle(roi_color,(ex,ey),(ex+ew,ey+eh),(0,148,0),2)
        
    cv.imshow('detect eye and face',flip_cam)
    if cv.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv.destroyAllWindows()

