import numpy as np  # Thư viện tính toán số học
import cv2  # Thư viện xử lý ảnh OpenCV
import pickle  # Thư viện để lưu/đọc model
from tensorflow.keras.models import Sequential  # Framework deep learning
import matplotlib.pyplot as plt  # Thư viện vẽ đồ thị
import pandas as pd  # Thư viện xử lý dữ liệu dạng bảng
import os  # Thư viện tương tác với hệ điều hành (Quản lý File/Folder)
from tensorflow.keras.utils import to_categorical  # Chuyển đổi nhãn sang one-hot encoding
from sklearn.metrics import confusion_matrix, classification_report  # Đánh giá model

################# 1. KHAI BÁO THAM SỐ #####################
path = "Test"  # Folder chứa ảnh test
testFile = 'test.csv'  # File chứa thông tin test
imageDimesions = (32, 32, 3)  # Kích thước ảnh đầu vào (32x32 pixel, 3 kênh màu)

# Tham số cho webcam
frameWidth = 640  # Chiều rộng frame webcam
frameHeight = 480  # Chiều cao frame webcam
brightness = 180  # Độ sáng camera
threshold = 0.75  # Ngưỡng độ tin cậy để chấp nhận một dự đoán
font = cv2.FONT_HERSHEY_SIMPLEX  # Font chữ sử dụng trong OpenCV


################# 2. CÁC HÀM XỬ LÝ ẢNH #####################
def preprocessing(img):
    """
    Tiền xử lý ảnh để chuẩn hóa đầu vào cho model
    Input: Ảnh BGR từ OpenCV
    Output: Ảnh xám đã được chuẩn hóa về khoảng [0,1]
    """
    # Chuyển sang ảnh xám (giảm phức tạp tính toán)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Cải thiện độ tương phản cục bộ bằng CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    equalized = clahe.apply(gray)

    # Chuẩn hóa ảnh về khoảng [0,1]
    normalized = equalized / 255.0

    return normalized


def detect_traffic_signs(image):
    """
    Phát hiện vị trí các biển báo trong ảnh
    Input: Frame ảnh từ webcam
    Output: Danh sách các vùng chứa biển báo tiềm năng [(x,y,w,h),...]
    """
    # Giảm kích thước ảnh để tăng tốc độ xử lý
    scale_percent = 50  # Tỷ lệ giảm kích thước
    width = int(image.shape[1] * scale_percent / 100)
    height = int(image.shape[0] * scale_percent / 100)
    scaled_image = cv2.resize(image, (width, height))

    # Tiền xử lý ảnh để phát hiện cạnh
    gray = cv2.cvtColor(scaled_image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)  # Làm mờ để giảm nhiễu
    edges = cv2.Canny(blurred, 60, 160)  # Phát hiện cạnh

    # Tìm các contour trong ảnh
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    potential_signs = []
    min_area = 250  # Diện tích tối thiểu của vùng chứa biển báo

    # Xử lý từng contour
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue

        # Xấp xỉ contour thành đa giác
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.05 * perimeter, True)

        # Kiểm tra số đỉnh của đa giác (biển báo thường có 3-12 đỉnh)
        vertices = len(approx)
        if vertices >= 3 and vertices <= 12:
            x, y, w, h = cv2.boundingRect(contour)
            # Kiểm tra tỷ lệ khung hình (biển báo thường có tỷ lệ gần 1:1)
            aspect_ratio = float(w) / h
            if 0.7 <= aspect_ratio <= 1.3:
                # Scale lại tọa độ về kích thước gốc
                x = int(x * 100 / scale_percent)
                y = int(y * 100 / scale_percent)
                w = int(w * 100 / scale_percent)
                h = int(h * 100 / scale_percent)
                potential_signs.append((x, y, w, h))

    return potential_signs


################# 3. LOAD MODEL VÀ CLASS NAMES #####################
def load_model():
    """
    Tải model đã được huấn luyện từ file
    Output: Model đã được huấn luyện để nhận dạng biển báo
    """
    pickle_in = open("model_trained_ver2.h5", "rb")  # Mở file model dạng binary
    model = pickle.load(pickle_in)  # Load model từ file
    return model


def getClassName(classNo):
    """
    Chuyển đổi số class thành tên biển báo tương ứng
    Input: Số thứ tự class (0-42)
    Output: Tên biển báo dạng text
    """
    # Mảng chứa tên các loại biển báo, index tương ứng với classNo
    classNames = [
        'Speed Limit 20 km/h',  # Class 0: Biển giới hạn tốc độ 20km/h
        'Speed Limit 30 km/h',  # Class 1: Biển giới hạn tốc độ 30km/h
        'Speed Limit 50 km/h',  # Class 2: Biển giới hạn tốc độ 50km/h
        'Speed Limit 60 km/h',  # Class 3: Biển giới hạn tốc độ 60km/h
        'Speed Limit 70 km/h',  # Class 4: Biển giới hạn tốc độ 70km/h
        'Speed Limit 80 km/h',  # Class 5: Biển giới hạn tốc độ 80km/h
        'End of Speed Limit 80 km/h',  # Class 6: Biển hết giới hạn tốc độ 80km/h
        'Speed Limit 100 km/h',  # Class 7: Biển giới hạn tốc độ 100km/h
        'Speed Limit 120 km/h',  # Class 8: Biển giới hạn tốc độ 120km/h
        # Các biển cấm
        'No passing',  # Class 9: Biển cấm vượt
        'No passing for vehicles over 3.5 metric tons',  # Class 10: Cấm vượt cho xe trên 3.5 tấn
        # Các biển ưu tiên
        'Right-of-way at the next intersection',  # Class 11: Ưu tiên tại nút giao tiếp theo
        'Priority road',  # Class 12: Đường ưu tiên
        'Yield',  # Class 13: Biển nhường đường
        'Stop',  # Class 14: Biển dừng lại
        # Các biển cấm khác
        'No vehicles',  # Class 15: Cấm phương tiện
        'Vehicles over 3.5 metric tons prohibited',  # Class 16: Cấm xe trên 3.5 tấn
        'No entry',  # Class 17: Cấm vào
        # Các biển cảnh báo
        'General caution',  # Class 18: Cảnh báo chung
        'Dangerous curve to the left',  # Class 19: Curve nguy hiểm bên trái
        'Dangerous curve to the right',  # Class 20: Curve nguy hiểm bên phải
        'Double curve',  # Class 21: Đường cong kép
        'Bumpy road',  # Class 22: Đường gồ ghề
        'Slippery road',  # Class 23: Đường trơn
        'Road narrows on the right',  # Class 24: Đường thu hẹp bên phải
        'Road work',  # Class 25: Công trường
        'Traffic signals',  # Class 26: Đèn tín hiệu
        'Pedestrians',  # Class 27: Người đi bộ
        'Children crossing',  # Class 28: Trẻ em qua đường
        'Bicycles crossing',  # Class 29: Xe đạp qua đường
        'Beware of ice/snow',  # Class 30: Cảnh báo băng/tuyết
        'Wild animals crossing',  # Class 31: Động vật hoang dã
        # Biển kết thúc
        'End of all speed and passing limits',  # Class 32: Kết thúc mọi giới hạn
        # Các biển chỉ dẫn
        'Turn right ahead',  # Class 33: Rẽ phải phía trước
        'Turn left ahead',  # Class 34: Rẽ trái phía trước
        'Ahead only',  # Class 35: Chỉ đi thẳng
        'Go straight or right',  # Class 36: Đi thẳng hoặc rẽ phải
        'Go straight or left',  # Class 37: Đi thẳng hoặc rẽ trái
        'Keep right',  # Class 38: Đi bên phải
        'Keep left',  # Class 39: Đi bên trái
        'Roundabout mandatory',  # Class 40: Bắt buộc đi vòng xuyến
        # Biển kết thúc lệnh cấm
        'End of no passing',  # Class 41: Kết thúc cấm vượt
        'End of no passing by vehicles over 3.5 metric tons'  # Class 42: Kết thúc cấm vượt cho xe trên 3.5 tấn
    ]
    return classNames[classNo]


def getSignCategory(classNo):
    """
    Phân loại biển báo theo nhóm và trả về màu sắc tương ứng
    Input: Số thứ tự class (0-42)
    Output: (Tên nhóm, Màu BGR tương ứng)
    """
    # Định nghĩa các nhóm biển báo
    speed_limit_signs = [0, 1, 2, 3, 4, 5, 7, 8]  # Biển giới hạn tốc độ
    prohibitory_signs = [9, 10, 15, 16, 17]  # Biển báo cấm
    warning_signs = [18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]  # Biển báo cảnh báo
    mandatory_signs = [33, 34, 35, 36, 37, 38, 39, 40]  # Biển báo hiệu lệnh
    end_signs = [6, 32, 41, 42]  # Biển báo hết hiệu lực hạn chế
    priority_signs = [11, 12, 13, 14]  # Biển báo ưu tiên

    # Phân loại nhóm và trả về tên cùng màu sắc
    if classNo in speed_limit_signs:
        return "Speed Limit", (255, 255, 0)  # Vàng
    elif classNo in prohibitory_signs:
        return "Prohibitory", (0, 0, 255)  # Đỏ
    elif classNo in warning_signs:
        return "Warning", (0, 165, 255)  # Cam
    elif classNo in mandatory_signs:
        return "Mandatory", (0, 255, 0)  # Xanh lá
    elif classNo in end_signs:
        return "End of Restriction", (128, 128, 128)  # Xám
    elif classNo in priority_signs:
        return "Priority", (255, 0, 0)  # Xanh dương
    else:
        return "Unknown", (255, 255, 255)  # Trắng


################# 4. LOAD VÀ XỬ LÝ DỮ LIỆU TEST #####################
def loadTestData():
    """
    Đọc và xử lý dữ liệu test từ file CSV
    Output: Mảng ảnh, nhãn và tên file tương ứng
    """
    # Đọc file CSV chứa thông tin test
    test_df = pd.read_csv(testFile)
    print("Total Test Images:", len(test_df))

    # Khởi tạo các list chứa dữ liệu
    images = []  # Chứa ảnh
    classNo = []  # Chứa nhãn class
    filenames = []  # Chứa tên file

    # Đọc từng ảnh và thêm vào list
    for index, row in test_df.iterrows():
        img_path = row['Path']  # Đường dẫn ảnh
        class_id = row['ClassId']  # Nhãn class

        # Đọc và resize ảnh về kích thước 32x32
        curImg = cv2.imread(img_path)
        if curImg is not None:
            curImg = cv2.resize(curImg, (32, 32))
            images.append(curImg)
            classNo.append(class_id)
            filenames.append(img_path)
        else:
            print(f"Warning: Could not read image {img_path}")

    # Chuyển list thành numpy array
    return np.array(images), np.array(classNo), filenames


################# 5. VISUALIZATION FUNCTIONS #####################
def plot_confusion_matrix(y_true, y_pred, class_names):
    """
    Vẽ confusion matrix cho kết quả dự đoán
    Input:
        y_true: nhãn thực tế
        y_pred: nhãn dự đoán
        class_names: tên các class
    Output: Hiển thị và lưu confusion matrix
    """
    # Tính confusion matrix
    cm = confusion_matrix(y_true, y_pred)

    # Thiết lập kích thước figure
    plt.figure(figsize=(15, 15))

    # Vẽ confusion matrix với colormap Blues
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()

    # Đặt nhãn cho các trục
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=90)
    plt.yticks(tick_marks, class_names)

    # Thêm giá trị vào từng ô của matrix
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black")

    # Điều chỉnh layout và nhãn trục
    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')

    # Lưu và hiển thị
    plt.savefig('confusion_matrix.png')
    plt.show()


################# 6. MAIN TEST FUNCTION #####################
def test_model():
    """
    Hàm chính để test model:
    - Load và xử lý dữ liệu test
    - Đánh giá model
    - Tạo báo cáo kết quả và visualization
    """
    # Load model và dữ liệu test
    model = load_model()
    print("Loading test data...")
    images, classNo, filenames = loadTestData()
    noOfClasses = 43  # Tổng số class (0-42)

    # Tiền xử lý ảnh test
    print("Preprocessing test images...")
    X_test = np.array(list(map(preprocessing, images)))  # Áp dụng preprocessing cho mọi ảnh
    X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], X_test.shape[2], 1)  # Reshape cho model
    y_test = to_categorical(classNo, noOfClasses)  # One-hot encoding nhãn

    # Đánh giá model
    print("\nEvaluating model...")
    score = model.evaluate(X_test, y_test, verbose=1)
    print('\nTest Performance:')
    print('Test Loss:', score[0])
    print('Test Accuracy:', f"{score[1] * 100:.2f}%")

    # Dự đoán trên tập test
    print("\nMaking predictions...")
    predictions = model.predict(X_test)
    y_pred = np.argmax(predictions, axis=1)  # Lấy class có xác suất cao nhất
    y_true = np.argmax(y_test, axis=1)  # Chuyển one-hot về nhãn gốc

    # Tạo danh sách tên class
    class_names = [getClassName(i) for i in range(noOfClasses)]

    # In báo cáo phân loại
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names))


################# 7. WEBCAM DETECTION #####################
def webcam_detection():
    """
    Hàm Nhận dạng biển báo qua webcam (camera)
    - Phát hiện vùng chứa biển báo tiềm năng
    - Phân loại biển báo
    - Chỉ số đúng phầm trăm biển báo
    """
    # Khởi tạo model và camera
    model = load_model()
    cap = cv2.VideoCapture(0)  # Mở webcam (camera số 0)

    # Tối ưu camera settings
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, frameWidth)  # Độ rộng frame
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, frameHeight)  # Chiều cao frame
    cap.set(cv2.CAP_PROP_BRIGHTNESS, brightness)  # Độ sáng
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Giảm buffer để giảm độ trễ
    cap.set(cv2.CAP_PROP_FPS, 30)  # Đặt FPS

    # Khởi tạo các biến đếm và cache
    frame_count = 0  # Đếm số frame đã xử lý
    process_every_n_frames = 2  # Chỉ xử lý mỗi n frame để tăng tốc
    previous_signs = []  # Cache kết quả phát hiện trước

    print("Starting webcam detection... Press 'q' to quit")

    while True:
        frame_count += 1
        ret, frame = cap.read()  # Đọc frame từ camera
        if not ret:
            continue

        display_frame = frame.copy()  # Tạo bản copy để vẽ kết quả

        # Chỉ xử lý mỗi n frame để tăng hiệu suất
        if frame_count % process_every_n_frames == 0:
            # Phát hiện các vùng có thể chứa biển báo
            potential_signs = detect_traffic_signs(frame)

            if potential_signs:
                previous_signs = []  # Reset cache nếu phát hiện biển báo mới

                # Xử lý từng vùng phát hiện được
                for (x, y, w, h) in potential_signs:
                    if w < 20 or h < 20:  # Bỏ qua vùng quá nhỏ
                        continue

                    # Cắt vùng chứa biển báo
                    sign_region = frame[y:y + h, x:x + w]
                    try:
                        # Tiền xử lý ảnh cho model
                        sign_region = cv2.resize(sign_region, (32, 32))
                        processed_img = preprocessing(sign_region)
                        processed_img = processed_img.reshape(1, 32, 32, 1)

                        # Dự đoán class của biển báo
                        predictions = model.predict(processed_img, verbose=0)
                        classIndex = np.argmax(predictions)  # Lấy class có xác suất cao nhất
                        probabilityValue = np.max(predictions)  # Lấy giá trị xác suất

                        # Chỉ hiển thị kết quả khi độ tin cậy vượt ngưỡng
                        if probabilityValue > threshold:
                            category, color = getSignCategory(classIndex)
                            previous_signs.append((x, y, w, h, classIndex, probabilityValue, category, color))
                    except:
                        continue

        # Trong vòng lặp while, phần vẽ kết quả lên frame,
        for (x, y, w, h, classIndex, probabilityValue, category, color) in previous_signs:
            className = getClassName(classIndex)
            # Vẽ khung với màu tương ứng với category
            cv2.rectangle(display_frame, (x, y), (x + w, y + h), color, 2)

            # Hiển thị số class, tên biển báo và category
            label = f"{classIndex}: {className[:20]}..." if len(className) > 20 else f"{classIndex}: {className}"
            category_label = f"[{category}]"
            confidence = f"{probabilityValue * 100:.1f}%"

            # Tính kích thước text để vẽ background
            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            (conf_w, conf_h), _ = cv2.getTextSize(confidence, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)

            # Vẽ background cho label (phía trên)
            cv2.rectangle(display_frame,
                          (x - 2, y - 35),
                          (x + label_w + 4, y - 5),
                          color, -1)  # -1 để fill màu

            # Vẽ background cho confidence (phía dưới)
            cv2.rectangle(display_frame,
                          (x - 2, y + h + 5),
                          (x + conf_w + 4, y + h + 35),
                          color, -1)

            # Vẽ background cho phân loại
            cv2.rectangle(display_frame,
                          (x + w + 5, y + h // 2 - 15),
                          (x + w + 5 + len(category_label) * 12, y + h // 2 + 15),
                          color, -1)

            # Vẽ số class, tên biển báo
            cv2.putText(display_frame, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)  # outline đen
            cv2.putText(display_frame, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)  # text trắng

            # Vẽ độ tin cậy
            cv2.putText(display_frame, confidence, (x, y + h + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4, cv2.LINE_AA)  # outline đen
            cv2.putText(display_frame, confidence, (x, y + h + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)  # text trắng

            # Vẽ phân loại
            cv2.putText(display_frame, category_label, (x + w + 10, y + h // 2 + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)  # outline đen
            cv2.putText(display_frame, category_label, (x + w + 10, y + h // 2 + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)  # text trắng

        # Hiển thị legend ở góc phải trên
        legend_y = 30
        legend_x = frameWidth - 200
        for cat_name, col in [("Speed limit", (255, 255, 0)),
                              ("Prohibitory", (0, 0, 255)),
                              ("Warning", (0, 165, 255)),
                              ("Mandatory", (0, 255, 0)),
                              ("End of Restriction", (128, 128, 128)),
                              ("Priority", (255, 0, 0))]:
            cv2.putText(display_frame, cat_name, (legend_x, legend_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
            legend_y += 20

        cv2.imshow("NHOM 9 - CAMERA", display_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


################# 8. MAIN PROGRAM #####################
def main():
    """
    Hàm main chính của chương trình
    Hiển thị menu và xử lý lựa chọn của người dùng
    """
    while True:
        # Hiển thị menu
        print("\nNhom 9 - Nhan Dang Bien Bao Giao Thong")
        print("1. Test Model and Generate Reports")  # Chọn 1 để test model
        print("2. Start Webcam Detection")  # Chọn 2 để khởi động webcam
        print("3. Exit")  # Chọn 3 để thoát

        # Nhận input từ người dùng
        choice = input("Enter your choice (1-3): ")

        # Xử lý lựa chọn
        if choice == '1':
            test_model()  # Chạy test và tạo báo cáo
        elif choice == '2':
            webcam_detection()  # Khởi động nhận dạng qua webcam
        elif choice == '3':
            print("Exiting program...")
            break  # Thoát chương trình
        else:
            print("Invalid choice! Please try again.")  # Thông báo lỗi nếu chọn sai


# Kiểm tra nếu file được chạy trực tiếp
if __name__ == "__main__":
    main() 