import numpy as np                                                                          # Thư viện tính toán số học và xử lý mảng đa chiều
import matplotlib.pyplot as plt                                                             # Thư viện vẽ đồ thị và hiển thị kết quả
# TensorFlow & Keras: Framework deep learning
from tensorflow.keras.models import Sequential                                              # Tạo mô hình tuần tự
from tensorflow.keras.layers import Dense                                                   # Layer fully connected
from tensorflow.keras.optimizers import Adam                                                # Thuật toán tối ưu Adam
from tensorflow.keras.utils import to_categorical                                           # Chuyển đổi label sang one-hot encoding
from tensorflow.keras.layers import Dropout, Flatten                                        # Layers để giảm overfitting và làm phẳng dữ liệu
from tensorflow.keras.layers import Dense, Dropout, Flatten, Input, Conv2D, MaxPooling2D    # Layers cho CNN
import cv2                                                                                  # OpenCV: Thư viện xử lý ảnh
from sklearn.model_selection import train_test_split                                        # Scikit-learn: Thư viện ML cho việc chia dữ liệu
import pickle                                                                               # Lưu/đọc model
import sys                                                                                  # Thao tác hệ thống
import os                                                                                   # Thư viện tương tác với hệ điều hành (Quản lý File/Folder)
import pandas as pd                                                                         # Xử lý dữ liệu dạng bảng
import random                                                                               # Tạo số ngẫu nhiên
from tensorflow.keras.preprocessing.image import ImageDataGenerator                         # ImageDataGenerator: Tăng cường dữ liệu

################# 1. KHAI BÁO THAM SỐ #####################
path = "myData"  # Folder chứa các class
labelFile = 'labels.csv'  # File chứa tên các class
batch_size_val = 50  # Số lượng ảnh xử lý cùng lúc
steps_per_epoch_val = 2000  # Số bước trong một epoch
epochs_val = 10 # Số epoch training
imageDimesions = (32,32,3)  # Kích thước ảnh đầu vào (32x32 pixel, 3 kênh màu RGB)
testRatio = 0.2    # 20% dữ liệu dùng cho testing
validationRatio = 0.2  # 20% dữ liệu training dùng cho validation

################# 2. LOAD DỮ LIỆU #####################
def loadData():
    """
    Hàm đọc dữ liệu từ các folder
    - Mỗi folder con tương ứng với một class
    - Tên folder là số thứ tự class (0, 1, 2,...)
    Returns:
        images: Mảng numpy chứa các ảnh
        classNo: Mảng numpy chứa nhãn class
        noOfClasses: Số lượng class
    """
    # Đọc ảnh từ folder
    count = 0       # Biến đếm số class
    images = []     # List chứa ảnh
    classNo = []    # List chứa nhãn
    myList = os.listdir(path)   # Lấy danh sách các folder con (mỗi folder là một class)
    print("Total Classes Detected:", len(myList))   # In số lượng class tìm thấy
    noOfClasses = len(myList)   # Số lượng class
    print("Importing Classes.....")     # Thông báo bắt đầu import dữ liệu
    
    # Lặp qua từng folder (class)
    for x in range(0, len(myList)):
        myPicList = os.listdir(path+"/"+str(count)) # Lấy danh sách ảnh trong folder
        for y in myPicList:
            # Đọc từng ảnh và thêm vào list
            curImg = cv2.imread(path+"/"+str(count)+"/"+y)  # Đọc từng ảnh 
            images.append(curImg)   # Thêm ảnh vào list
            classNo.append(count)   # Thêm nhãn class
        print(count, end=" ")       # In số class đang xử lý
        count += 1
    print(" ")
    # Chuyển list thành numpy array để xử lý hiệu quả hơn
    return np.array(images), np.array(classNo), noOfClasses

################# 3. XỬ LÝ ẢNH #####################
def grayscale(img):
    """
    Tiền xử lý ảnh:
    1. Chuyển sang ảnh xám
    2. Cân bằng histogram để cải thiện độ tương phản
    3. Normalize pixel values về khoảng [0,1]
    """
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img

def equalize(img):
    """
    Cân bằng histogram để cải thiện độ tương phản
    Input: Ảnh grayscale
    Output: Ảnh đã cân bằng histogram
    """
    img = cv2.equalizeHist(img)
    return img

def preprocessing(img):
    """
    Tiền xử lý ảnh hoàn chỉnh:
    1. Chuyển sang grayscale
    2. Cân bằng histogram
    3. Normalize pixel values
    Input: Ảnh gốc
    Output: Ảnh đã xử lý
    """
    img = grayscale(img)     # Chuyển sang ảnh xám
    img = equalize(img)      # Cân bằng histogram
    img = img/255            # Normalize về khoảng [0,1]
    return img

################# 4. XÂY DỰNG MODEL CNN #####################
def myModel():
    """
    Xây dựng và trả về model CNN
    Kiến trúc:
    1. Input layer (32x32x1)
    2. 2 Conv blocks với các params khác nhau
    3. Dense layers với dropout
    4. Output layer (softmax)
    """
    # Định nghĩa các tham số của model
    no_Of_Filters = 60         # Số lượng filters trong Conv layers đầu 
    size_of_Filter = (5, 5)    # Kích thước Kernel cho Conv layers đầu
    size_of_Filter2 = (3, 3)   # Kích thước Kernel Conv layers sau
    size_of_pool = (2, 2)      # Kích thước MaxPooling
    no_Of_Nodes = 500          # Số nodes trong Dense layer
    
    # Khởi tạo model
    model = Sequential()
    
    # Input layer
    model.add(Input(shape=(imageDimesions[0], imageDimesions[1], 1)))
    
    ## Block Conv đầu tiên
    # Conv->Conv->MaxPool
    model.add(Conv2D(no_Of_Filters, size_of_Filter, activation='relu'))     # 60 filters, 5x5
    model.add(Conv2D(no_Of_Filters, size_of_Filter, activation='relu'))     # 60 filters, 5x5
    model.add(MaxPooling2D(pool_size=size_of_pool))     # Giảm kích thước feature map
    
    ## Block Conv thứ hai
    # Conv->Conv->MaxPool->Dropout
    model.add(Conv2D(no_Of_Filters//2, size_of_Filter2, activation='relu')) # 30 filters, 3x3
    model.add(Conv2D(no_Of_Filters//2, size_of_Filter2, activation='relu')) # 30 filters, 3x3
    model.add(MaxPooling2D(pool_size=size_of_pool))
    model.add(Dropout(0.5)) # Dropout 50% để giảm overfitting

    # Fully connected layers
    model.add(Flatten())    # Làm phẳng feature map
    model.add(Dense(no_Of_Nodes, activation='relu'))    # Dense layer với 500 nodes
    model.add(Dropout(0.5)) # Thêm dropout
    model.add(Dense(noOfClasses, activation='softmax'))  # Output layer, softmax cho classification
    
    # Compile model
    model.compile(Adam(learning_rate=0.001),        # Dùng Adam optimizer, learning rate 0.001
                 loss='categorical_crossentropy',       # Loss function cho multi-class classification
                 metrics=['accuracy'])      # Metric để đánh giá model
    return model

################# 5. LƯU HISTORY #####################
def save_training_history(history):
    """
    Lưu lịch sử training vào file CSV
    Input: history object từ model.fit()
    Output: File CSV chứa metrics theo từng epoch
    """
    # Tạo DataFrame từ history
    history_df = pd.DataFrame({
        'epoch': range(1, len(history.history['loss']) + 1),
        'train_loss': history.history['loss'],
        'train_accuracy': history.history['accuracy'],
        'val_loss': history.history['val_loss'],
        'val_accuracy': history.history['val_accuracy']
    })
    
    # Lưu vào file CSV
    history_df.to_csv('training_history.csv', index=False)
    print("Training history saved to training_history.csv")

################# 6. TRAINING PROCESS #####################
if __name__ == "__main__":
    """
    Quy trình training chính:
    1. Load và chia dữ liệu
    2. Tiền xử lý ảnh
    3. Data augmentation
    4. Training
    5. Lưu kết quả và visualize
    """
    # Load and split data
    images, classNo, noOfClasses = loadData()   # Load dữ liệu từ folder
    
    # Chia thành train và test
    X_train, X_test, y_train, y_test = train_test_split(images, classNo, test_size=testRatio)
    
    # Chia train thành train và validation
    X_train, X_validation, y_train, y_validation = train_test_split(X_train, y_train, test_size=validationRatio)

    # In kích thước các tập dữ liệu
    print("Data Shapes")
    print("Train", end=""); print(X_train.shape, y_train.shape)
    print("Validation", end=""); print(X_validation.shape, y_validation.shape)
    print("Test", end=""); print(X_test.shape, y_test.shape)

    ################# 7. VISUALIZATION DATASET #####################
    """
    Tạo biểu đồ hiển thị phân bố dữ liệu trong tập training
    Input: 
        - labelFile: File CSV chứa thông tin tên các class
        - y_train: Nhãn của tập training
        - noOfClasses: Số lượng class
    Output:
        - Biểu đồ cột thể hiện số lượng ảnh của mỗi class
    """
    
    # Đọc file chứa tên các class
    data = pd.read_csv(labelFile)
    # Thống kê số lượng mẫu mỗi class
    num_of_samples = []
    for i in range(noOfClasses):
        num_of_samples.append(len(np.where(y_train == i)[0])) 
    
    # Vẽ biểu đồ
    plt.figure(figsize=(12, 4))
    plt.bar(range(0, noOfClasses), num_of_samples)
    plt.title("Distribution of the training dataset")
    plt.xlabel("Class number")
    plt.ylabel("Number of images")
    plt.show()

    ################# 8. PREPROCESSING #####################
    """
    Tiền xử lý tất cả ảnh trong các tập dữ liệu
    Input:
        - X_train, X_validation, X_test: Các tập dữ liệu ảnh gốc
    Output:
        - Các tập dữ liệu đã được xử lý và reshape cho CNN
        - Shape mới: (số_ảnh, 32, 32, 1)
    """
    # Preprocess images
    X_train = np.array(list(map(preprocessing, X_train)))
    X_validation = np.array(list(map(preprocessing, X_validation)))
    X_test = np.array(list(map(preprocessing, X_test)))

    # Reshape for CNN
    X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], X_train.shape[2], 1)
    X_validation = X_validation.reshape(X_validation.shape[0], X_validation.shape[1], X_validation.shape[2], 1)
    X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], X_test.shape[2], 1)

    ################# 9. DATA AUGMENTATION #####################
    """
    Tăng cường dữ liệu để tránh overfitting
    Input:
        - X_train: Tập training đã qua tiền xử lý
    Output:
        - Generator tạo ra các biến thể của ảnh training
        - Các biến đổi: dịch, xoay, zoom, shear
    """
    # Data augmentation
    dataGen = ImageDataGenerator(
        width_shift_range=0.1,  # Dịch ngang ±10%
        height_shift_range=0.1, # Dịch dọc ±10%
        zoom_range=0.2,         # Zoom in/out 20%
        shear_range=0.1,        # Biến dạng góc 10%
        rotation_range=10)      # Xoay ±10 độ

    dataGen.fit(X_train)

    ################# 10. CONVERT LABELS #####################
    """
    Chuyển đổi nhãn sang dạng one-hot encoding
    Input:
        - y_train, y_validation, y_test: Nhãn dạng số nguyên
        - noOfClasses: Số lượng class
    Output:
        - Nhãn dạng one-hot vector
        - Shape mới: (số_mẫu, số_class)
    """
    # Convert labels to categorical
    y_train = to_categorical(y_train, noOfClasses)
    y_validation = to_categorical(y_validation, noOfClasses)
    y_test = to_categorical(y_test, noOfClasses)

    ################# 11. TRAIN MODEL #####################
    """
    Huấn luyện model với dữ liệu đã chuẩn bị
    Input:
        - Model CNN đã định nghĩa
        - Dữ liệu training và validation đã xử lý
        - Các tham số: batch_size, epochs
    Output:
        - Model đã train
        - History object chứa các metrics theo epoch
    """
    # Train model
    model = myModel()
    print(model.summary())

    history = model.fit(dataGen.flow(X_train, y_train,
                                batch_size=batch_size_val),
                   steps_per_epoch=None,  # Để TensorFlow tự tính
                   epochs=epochs_val,
                   validation_data=(X_validation, y_validation),
                   shuffle=True)

    ################# 12. SAVE HISTORY #####################
    """
    Lưu lịch sử training
    Input:
        - history object từ quá trình training
    Output:
        - File CSV chứa các metrics theo epoch:
            + Loss và accuracy của tập training
            + Loss và accuracy của tập validation
    """
    # Save training history to CSV
    save_training_history(history)

    ################# 13. VISUALIZATION RESULTS #####################
    """
    Vẽ đồ thị kết quả training
    Input:
        - history object chứa metrics training
    Output:
        - Đồ thị Loss
        - Đồ thị Accuracy
    """
    # Vẽ đồ thị Loss
    plt.figure(1)
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.legend(['training', 'validation'])
    plt.title('Loss')
    plt.xlabel('epoch')
    
    # Vẽ đồ thị Accuracy
    plt.figure(2)
    plt.plot(history.history['accuracy'])
    plt.plot(history.history['val_accuracy'])
    plt.legend(['training', 'validation'])
    plt.title('Accuracy')
    plt.xlabel('epoch')
    plt.show()

    ################# 14. SAVE MODEL #####################
    """
    Lưu model đã train để sử dụng sau
    Input:
        - Model đã train xong
    Output:
        - File .h5 chứa trọng số và kiến trúc model
    """
    # Save model
    pickle_out = open("model_trained_ver2.h5", "wb")
    pickle.dump(model, pickle_out)
    pickle_out.close()

    ################# 15. SAVE TEST DATA #####################
    """
    Lưu dữ liệu test để đánh giá model sau này
    Input:
        - X_test: Dữ liệu test đã xử lý
        - y_test: Nhãn test đã chuyển đổi
    Output:
        - File .npy chứa dữ liệu test
        - File .npy chứa nhãn test
    """
    # Save test data for later evaluation
    np.save('X_test.npy', X_test)
    np.save('y_test.npy', y_test)