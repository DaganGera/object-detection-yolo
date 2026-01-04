import torch
import cv2

model = torch.hub.load('ultralytics/yolov5', 'yolov5n')
    
img = cv2.imread('download (1).jpeg')
img = cv2.resize(img,(1000, 650))

result = model(img)
print('result: ', result)

data_frame = result.pandas().xyxy[0]
print('data_frame:')
print(data_frame)

indexes = data_frame.index
for index in indexes:
    x1 = int(data_frame['xmin'][index])
    y1 = int(data_frame['ymin'][index])
    x2 = int(data_frame['xmax'][index])
    y2 = int(data_frame['ymax'][index ])

    # Find label name
    label = data_frame['name'][index ]
    # Find confidance score of the model
    conf = data_frame['confidence'][index]
    text = label + ' ' + str(conf.round(decimals= 2))

    cv2.rectangle(img, (x1,y1), (x2,y2), (255,255,0), 2)
    cv2.putText(img, text, (x1,y1-5), cv2.FONT_HERSHEY_PLAIN, 2,
                (255,255,0), 2)

cv2.imshow('IMAGE', img)
cv2.waitKey(0)