import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter import Label, Button
import numpy as np
import cv2
import pickle
import csv
import os
from datetime import datetime
from PIL import Image, ImageTk, ImageFilter
from tkinter import BOTTOM

# Load the trained model
with open("model_trained_ver2.h5", "rb") as model_file:
    model = pickle.load(model_file)

# Dictionary to label all traffic sign classes
classes = {
    0: 'Speed limit (20km/h)',
    1: 'Speed limit (30km/h)',
    2: 'Speed limit (50km/h)',
    3: 'Speed limit (60km/h)',
    4: 'Speed limit (70km/h)',
    5: 'Speed limit (80km/h)',
    6: 'End of speed limit (80km/h)',
    7: 'Speed limit (100km/h)',
    8: 'Speed limit (120km/h)',
    9: 'No passing',
    10: 'No passing veh over 3.5 tons',
    11: 'Right-of-way at intersection',
    12: 'Priority road',
    13: 'Yield',
    14: 'Stop',
    15: 'No vehicles',
    16: 'Veh > 3.5 tons prohibited',
    17: 'No entry',
    18: 'General caution',
    19: 'Dangerous curve left',
    20: 'Dangerous curve right',
    21: 'Double curve',
    22: 'Bumpy road',
    23: 'Slippery road',
    24: 'Road narrows on the right',
    25: 'Road work',
    26: 'Traffic signals',
    27: 'Pedestrians',
    28: 'Children crossing',
    29: 'Bicycles crossing',
    30: 'Beware of ice/snow',
    31: 'Wild animals crossing',
    32: 'End speed + passing limits',
    33: 'Turn right ahead',
    34: 'Turn left ahead',
    35: 'Ahead only',
    36: 'Go straight or right',
    37: 'Go straight or left',
    38: 'Keep right',
    39: 'Keep left',
    40: 'Roundabout mandatory',
    41: 'End of no passing',
    42: 'End no passing veh > 3.5 tons'
}

# Global variables to store the blur level and image dimensions
blur_level = 0
image_width = 32
image_height = 32
result_file = "recognition_result.csv"

# Initialize the GUI
top = tk.Tk()
top.geometry('1200x750')
top.minsize(1200, 750)  # Đặt kích thước tối thiểu cho cửa sổ là 1200x750
top.title('010100086901-XỬ LÝ ẢNH VÀ THỊ GIÁC MÁY TÍNH-NHÓM 9')
top.configure(background='#E8EAF6')

# Tạo tiêu đề chính và nhóm
heading = Label(top, text="NHẬN DẠNG BIỂN BÁO GIAO THÔNG", pady=20, font=('Times New Roman', 25, 'bold'))
heading.configure(background='#E8EAF6', foreground='#5E35B1')
heading.pack()
group_label = Label(top, text="NHÓM 9", pady=20, font=('Times New Roman', 25, 'bold'))
group_label.configure(background='#E8EAF6', foreground='#5E35B1')
group_label.pack()

# Thêm nhãn "Hãy cho hình ảnh"
instruction_label = Label(top, text="Hãy cho hình ảnh", pady=10, font=('Times New Roman', 25, 'bold'))
instruction_label.configure(background='#E8EAF6', foreground='#FF0000')  # Màu chữ đỏ
instruction_label.pack()

# Frame for displaying the image
sign_image = Label(top, background='#E8EAF6')
sign_image.pack(pady=20)

# Label for displaying classification result
label = Label(top, background='#E8EAF6', font=('Times New Roman', 15, 'bold'))
label.pack()

# Global variables to store classification result and uploaded image
result_text = ""
uploaded_image = None


def save_to_result(sign_name, accuracy, source="Image"):
    """Save recognition result to result file"""
    if not os.path.exists(result_file):
        with open(result_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['Timestamp', 'Sign Name', 'Accuracy', 'Source'])

    with open(result_file, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        timestamp = f'"{datetime.now().strftime("%m/%d/%Y %I:%M:%S %p")}"'
        writer.writerow([timestamp, sign_name, f"{accuracy:.2f}%", source])


def preprocess_image(img):
    """
    Preprocess the uploaded image for classification.
    - Resize the image
    - Convert to grayscale
    - Normalize pixel values
    """
    img = img.resize((image_width, image_height))  # Resize image
    img = np.array(img)  # Convert to NumPy array
    img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)  # Convert to grayscale
    img = img / 255.0  # Normalize pixel values
    img = img.reshape(1, image_width, image_height, 1)  # Reshape for model input
    return img


def classify(file_path):
    """Classify the uploaded image using average blur"""
    global result_text, blur_level
    try:
        img = Image.open(file_path)  # Open the image file

        # Apply average blur if specified
        if blur_level > 0:
            kernel_size = 2 * blur_level + 1
            img = img.filter(ImageFilter.BoxBlur(kernel_size))

        img = preprocess_image(img)  # Preprocess the image
        pred = model.predict(img)  # Make prediction
        class_index = np.argmax(pred)  # Get the class index
        sign = classes[class_index]  # Get the class name
        accuracy = np.max(pred) * 100  # Calculate the accuracy
        save_to_result(sign, accuracy, "Image Upload")  # Lưu vào kết quả
        result_text = f'{sign}\nAccuracy: {accuracy:.2f}%'
        label.configure(foreground='#5E35B1', text=result_text, font=('Times New Roman', 20, 'bold'))  # Display result
    except Exception as e:
        print(f"Error during prediction: {e}")
        label.configure(foreground='#5E35B1', text="Prediction Error", font=('Times New Roman', 20, 'bold'))


def show_classify_button(file_path):
    """
    Display the 'Nhận dạng' and 'Phân loại' button after the image is uploaded.
    """
    # Tạo frame để chứa 2 nút
    button_container = tk.Frame(top, bg='#E8EAF6')
    button_container.place(relx=0.79, rely=0.46)

    # Nút nhận dạng
    classify_b = Button(button_container,
                        text="Nhận dạng",
                        command=lambda: classify(file_path),
                        padx=10, pady=5)
    classify_b.configure(background='#5E35B1',
                         foreground='white',
                         font=('Times New Roman', 15, 'bold'),
                         width=15)
    classify_b.pack(pady=5)

    # Nút phân loại
    categorize_b = Button(button_container,
                          text="Phân loại",
                          command=lambda: show_category(file_path),
                          padx=10, pady=5)
    categorize_b.configure(background='#5E35B1',
                           foreground='white',
                           font=('Times New Roman', 15, 'bold'),
                           width=15)
    categorize_b.pack(pady=5)


def show_category(file_path):
    """
    Show category of the traffic sign
    """
    global result_text
    try:
        img = Image.open(file_path)

        # Áp dụng lọc mờ nếu được thiết lập
        if blur_level > 0:
            kernel_size = 2 * blur_level + 1
            img = img.filter(ImageFilter.BoxBlur(kernel_size))

        img = preprocess_image(img)
        pred = model.predict(img)
        class_index = np.argmax(pred)

        # Lấy thông tin phân loại
        category, color = getSignCategory(class_index)

        # Hiển thị kết quả phân loại
        category_text = f"Types of traffic signs: {category}"
        label.configure(foreground='#5E35B1', text=category_text)

    except Exception as e:
        print(f"Error during categorization: {e}")
        label.configure(foreground='#5E35B1', text="Categorization Error")


def update_blurred_image():
    """Update the displayed image with the current blur level and size."""
    global uploaded_image
    if uploaded_image is not None:
        # Giới hạn kích thước hình ảnh tối đa (ví dụ: 300x300)
        max_width = 300
        max_height = 300

        # Lấy kích thước ban đầu của ảnh
        width, height = uploaded_image.size

        # Tính toán tỷ lệ để giữ nguyên tỷ lệ khung hình
        ratio = min(max_width / width, max_height / height)
        new_size = (int(width * ratio), int(height * ratio))

        # Thay đổi kích thước ảnh
        resized_img = uploaded_image.resize(new_size)

        # Áp dụng lọc trung bình nếu cần
        if blur_level > 0:
            kernel_size = 2 * blur_level + 1  # Đảm bảo kích thước kernel là số lẻ
            resized_img = resized_img.filter(ImageFilter.BoxBlur(kernel_size))

        # Hiển thị ảnh đã thay đổi kích thước
        im = ImageTk.PhotoImage(resized_img)
        sign_image.configure(image=im)
        sign_image.image = im


def upload_image():
    """
    Upload an image file and display it on the screen.
    """
    global uploaded_image
    try:
        file_path = filedialog.askopenfilename()
        uploaded_image = Image.open(file_path)
        update_blurred_image()  # Display the uploaded image
        label.configure(text='')
        # Cập nhật dòng chữ thành "Hình ảnh"
        instruction_label.configure(text="Hình ảnh")
        show_classify_button(file_path)  # Show the 'Nhận dạng' button
    except Exception as e:
        print(e)


def view_result():
    """View recognition result"""
    if not os.path.exists(result_file):
        messagebox.showinfo("Thông báo", "Chưa có kết quả nhận dạng!")
        return

    try:
        # Mở file CSV trực tiếp
        os.system(f'start {result_file}')
    except Exception as e:
        messagebox.showerror("Lỗi", f"Không thể đọc file kết quả: {str(e)}")


# Thêm biến toàn cục để kiểm soát trạng thái nút và cửa sổ
settings_window = None
settings_button_enabled = True


def open_settings():
    """Open settings window for average blur adjustment"""
    global settings_window, blur_slider, settings_button_enabled

    # Kiểm tra nếu nút đang bị khóa hoặc cửa sổ đã mở
    if not settings_button_enabled or settings_window is not None:
        return

    # Khóa nút cài đặt
    settings_button_enabled = True

    # Tạo cửa sổ cài đặt
    settings_window = tk.Toplevel(top)
    settings_window.title("Cài đặt")
    settings_window.geometry('400x400')
    settings_window.configure(background='#E8EAF6')
    settings_window.resizable(False, False)
    settings_window.focus_force()

    # Tiêu đề
    Label(settings_window, text="Cài đặt",
          font=('Times New Roman', 23, 'bold'),
          bg='#E8EAF6',
          fg='#5E35B1').pack(pady=20)

    # Label độ mờ
    Label(settings_window, text="Độ mờ (0 - 10)",
          font=('Times New Roman', 20),
          bg='#E8EAF6',
          fg='#1976D2').pack(pady=20)

    # Thanh slider
    blur_slider = tk.Scale(settings_window,
                           from_=0, to=10,
                           orient="horizontal",
                           length=300,
                           bg='#E8EAF6',
                           highlightthickness=0,
                           troughcolor='#90CAF9',
                           activebackground='#64B5F6')
    blur_slider.set(blur_level)
    blur_slider.pack(pady=10)

    # Nút lưu
    save_button = Button(settings_window,
                         text="Lưu cài đặt",
                         command=save_settings,
                         font=('Times New Roman', 15, 'bold'),
                         bg='#81C784',
                         fg='black',
                         activebackground='#FFFFFF',
                         width=15,
                         relief='raised',
                         cursor='hand2')
    save_button.pack(pady=20)

    # Xử lý đóng cửa sổ
    settings_window.protocol("WM_DELETE_WINDOW", close_settings_window)

    # Đặt vị trí cửa sổ cài đặt ở giữa cửa sổ chính
    center_window(settings_window)


def close_settings_window():
    """Close settings window and re-enable settings button"""
    global settings_window, settings_button_enabled
    if settings_window is not None:
        settings_window.destroy()
        settings_window = None

    # Mở khóa nút cài đặt
    settings_button_enabled = True
    settings_btn.configure(state='normal')


def center_window(window):
    """Center a window on the screen"""
    window.update_idletasks()
    width = window.winfo_width()
    height = window.winfo_height()
    x = (window.winfo_screenwidth() // 2) - (width // 2)
    y = (window.winfo_screenheight() // 2) - (height // 2)
    window.geometry('{}x{}+{}+{}'.format(width, height, x, y))


def save_settings():
    """Save settings but keep window open"""
    global blur_level
    blur_level = blur_slider.get()
    # Lưu cài đặt vào file
    with open("settings.txt", "w") as f:
        f.write(f"{blur_level}\n")
        f.write(f"{image_width}\n")
        f.write(f"{image_height}\n")
    update_blurred_image()  # Cập nhật ảnh với độ mờ mới
    messagebox.showinfo("Cài đặt", "Cài đặt đã được lưu.")
    close_settings_window()


def exit_program():
    """
    Exit the application when the user confirms.
    """
    if messagebox.askyesno("Thoát", "Bạn có chắc chắn muốn thoát?"):
        top.quit()


def detect_traffic_signs(image):
    """
    Phát hiện vị trí các biển báo trong ảnh
    """
    scale_percent = 50
    width = int(image.shape[1] * scale_percent / 100)
    height = int(image.shape[0] * scale_percent / 100)
    scaled_image = cv2.resize(image, (width, height))

    gray = cv2.cvtColor(scaled_image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blurred, 60, 160)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    potential_signs = []
    min_area = 250

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue

        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.05 * perimeter, True)

        vertices = len(approx)
        if vertices >= 3 and vertices <= 12:
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = float(w) / h
            if 0.7 <= aspect_ratio <= 1.3:
                x = int(x * 100 / scale_percent)
                y = int(y * 100 / scale_percent)
                w = int(w * 100 / scale_percent)
                h = int(h * 100 / scale_percent)
                potential_signs.append((x, y, w, h))

    return potential_signs


def getSignCategory(classNo):
    """
    Phân loại biển báo theo nhóm và trả về màu sắc tương ứng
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
        return "Speed limit", (255, 255, 0)  # Vàng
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


def run_traffic_sign_classification():
    """
    Hàm Nhận dạng biển báo qua webcam (camera)
    """
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BRIGHTNESS, 180)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FPS, 30)

    threshold = 0.75

    frame_count = 0
    process_every_n_frames = 2
    previous_signs = []

    while True:
        frame_count += 1
        ret, frame = cap.read()
        if not ret:
            continue

        display_frame = frame.copy()

        if frame_count % process_every_n_frames == 0:
            potential_signs = detect_traffic_signs(frame)

            if potential_signs:
                previous_signs = []

                for (x, y, w, h) in potential_signs:
                    if w < 20 or h < 20:
                        continue

                    sign_region = frame[y:y + h, x:x + w]
                    try:
                        sign_region = cv2.resize(sign_region, (32, 32))
                        processed_img = cv2.cvtColor(sign_region, cv2.COLOR_BGR2GRAY)
                        processed_img = processed_img / 255.0
                        processed_img = processed_img.reshape(1, 32, 32, 1)

                        predictions = model.predict(processed_img, verbose=0)
                        classIndex = np.argmax(predictions)
                        probabilityValue = np.max(predictions)

                        if probabilityValue > threshold:
                            category, color = getSignCategory(classIndex)
                            previous_signs.append((x, y, w, h, classIndex, probabilityValue, category, color))

                            # Lưu vào kết quả
                            sign_name = classes[classIndex]
                            save_to_result(sign_name, probabilityValue * 100, "Camera")
                    except:
                        continue

        for (x, y, w, h, classIndex, probabilityValue, category, color) in previous_signs:
            className = classes[classIndex]
            cv2.rectangle(display_frame, (x, y), (x + w, y + h), color, 2)

            label = f"{classIndex}: {className[:20]}..." if len(className) > 20 else f"{classIndex}: {className}"
            category_label = f"[{category}]"
            confidence = f"{probabilityValue * 100:.1f}%"

            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            (conf_w, conf_h), _ = cv2.getTextSize(confidence, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)

            # Draw backgrounds
            cv2.rectangle(display_frame, (x - 2, y - 35), (x + label_w + 4, y - 5), color, -1)
            cv2.rectangle(display_frame, (x - 2, y + h + 5), (x + conf_w + 4, y + h + 35), color, -1)
            cv2.rectangle(display_frame, (x + w + 5, y + h // 2 - 15),
                          (x + w + 5 + len(category_label) * 12, y + h // 2 + 15), color, -1)

            # Draw text with outlines
            cv2.putText(display_frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(display_frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
                        cv2.LINE_AA)

            cv2.putText(display_frame, confidence, (x, y + h + 25), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4,
                        cv2.LINE_AA)
            cv2.putText(display_frame, confidence, (x, y + h + 25), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2,
                        cv2.LINE_AA)

            cv2.putText(display_frame, category_label, (x + w + 10, y + h // 2 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(display_frame, category_label, (x + w + 10, y + h // 2 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 2, cv2.LINE_AA)

        # Draw legend
        legend_y = 30
        legend_x = frame.shape[1] - 200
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


def preprocess_image_for_camera(img):
    """
    Preprocess the real-time camera frame (grayscale and normalization).
    """
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.equalizeHist(img)
    img = img / 255.0
    return img


# Buttons area
button_frame = tk.Frame(top, bg='#E8EAF6')
button_frame.pack(side=BOTTOM, pady=20)

# Button for uploading an image
upload = Button(button_frame, text="Tải ảnh", command=upload_image, padx=10, pady=5)
upload.configure(background='#81C784', foreground='black', font=('Times New Roman', 15, 'bold'), width=15)
upload.grid(row=0, column=0, padx=10)

# Button for running real-time camera classification
camera_btn = Button(button_frame, text="Sử dụng camera", command=run_traffic_sign_classification, padx=10, pady=5)
camera_btn.configure(background='#81C784', foreground='black', font=('Times New Roman', 15, 'bold'), width=15)
camera_btn.grid(row=0, column=2, padx=10)

# Button for opening settings
settings_btn = Button(button_frame, text="Cài đặt", command=open_settings, padx=10, pady=5)
settings_btn.configure(background='#81C784', foreground='black', font=('Times New Roman', 15, 'bold'), width=15)
settings_btn.grid(row=0, column=3, padx=10)

# Button to view result - open CSV directly
results_btn = Button(button_frame, text="Xuất kết quả", command=view_result, padx=10, pady=5)
results_btn.configure(background='#81C784', foreground='black', font=('Times New Roman', 15, 'bold'), width=15)
results_btn.grid(row=0, column=4, padx=10)

# Button to exit the application
exit_btn = Button(button_frame, text="Thoát", command=exit_program, padx=10, pady=5)
exit_btn.configure(background='#81C784', foreground='black', font=('Times New Roman', 15, 'bold'), width=15)
exit_btn.grid(row=0, column=5, padx=10)

top.mainloop()