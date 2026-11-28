import os
import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import tensorflow as tf
from class_names import CLASS_NAMES
from preprocess import prepare_for_model

MODEL_PATH = os.path.join('model', 'traffic_sign_model.keras')

class App:
    def __init__(self, root):
        self.root = root
        self.root.title('Traffic Sign Recognition')
        self.root.geometry('980x720')
        self.root.configure(bg='#111827')
        self.model = None
        self.cap = None
        self.running = False

        tk.Label(root, text='TRAFFIC SIGN RECOGNITION', font=('Arial', 24, 'bold'), fg='white', bg='#111827').pack(pady=(20, 5))
        tk.Label(root, text='CNN-based image, video and webcam classifier', font=('Arial', 11), fg='#cbd5e1', bg='#111827').pack(pady=(0, 15))

        buttons = tk.Frame(root, bg='#111827')
        buttons.pack()
        for text, command in [('Upload Image', self.upload_image), ('Upload Video', self.upload_video), ('Start Webcam', self.start_webcam), ('Stop', self.stop)]:
            tk.Button(buttons, text=text, command=command, width=16, font=('Arial', 11, 'bold'), padx=8, pady=8).pack(side='left', padx=6)

        self.image_label = tk.Label(root, bg='#0f172a', width=760, height=450)
        self.image_label.pack(pady=18)
        self.prediction = tk.Label(root, text='Prediction: -', font=('Arial', 18, 'bold'), fg='white', bg='#111827')
        self.prediction.pack()
        self.confidence = tk.Label(root, text='Confidence: -', font=('Arial', 14), fg='#cbd5e1', bg='#111827')
        self.confidence.pack(pady=5)
        self.status = tk.Label(root, text='Train the model first with: python train.py', font=('Arial', 10), fg='#94a3b8', bg='#111827')
        self.status.pack(pady=8)
        root.protocol('WM_DELETE_WINDOW', self.close)

    def get_model(self):
        if self.model is None:
            if not os.path.exists(MODEL_PATH):
                messagebox.showerror('Model missing', 'model/traffic_sign_model.keras was not found.\n\nRun: python train.py')
                return None
            self.status.config(text='Loading model...')
            self.root.update_idletasks()
            self.model = tf.keras.models.load_model(MODEL_PATH)
            self.status.config(text='Model loaded successfully.')
        return self.model

    def classify(self, frame):
        model = self.get_model()
        if model is None:
            return None
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        probs = model.predict(prepare_for_model(rgb), verbose=0)[0]
        idx = int(np.argmax(probs))
        return CLASS_NAMES[idx], float(probs[idx])

    def show_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        img.thumbnail((760, 450))
        photo = ImageTk.PhotoImage(img)
        self.image_label.config(image=photo, width=760, height=450)
        self.image_label.image = photo

    def upload_image(self):
        self.stop()
        path = filedialog.askopenfilename(filetypes=[('Images', '*.png *.jpg *.jpeg *.bmp *.ppm')])
        if not path:
            return
        frame = cv2.imread(path)
        if frame is None:
            messagebox.showerror('Error', 'Could not read that image.')
            return
        result = self.classify(frame)
        if result:
            label, conf = result
            self.prediction.config(text=f'Prediction: {label}')
            self.confidence.config(text=f'Confidence: {conf*100:.2f}%')
        self.show_frame(frame)

    def upload_video(self):
        path = filedialog.askopenfilename(filetypes=[('Videos', '*.mp4 *.avi *.mov *.mkv')])
        if path:
            self.start_capture(path)

    def start_webcam(self):
        self.start_capture(0)

    def start_capture(self, source):
        self.stop()
        if self.get_model() is None:
            return
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            messagebox.showerror('Error', 'Could not open the video source.')
            return
        self.running = True
        self.update_video()

    def update_video(self):
        if not self.running or self.cap is None:
            return
        ok, frame = self.cap.read()
        if not ok:
            self.stop()
            return
        h, w = frame.shape[:2]
        size = int(min(h, w) * 0.55)
        x1, y1 = (w-size)//2, (h-size)//2
        roi = frame[y1:y1+size, x1:x1+size]
        result = self.classify(roi)
        if result:
            label, conf = result
            self.prediction.config(text=f'Prediction: {label}')
            self.confidence.config(text=f'Confidence: {conf*100:.2f}%')
            cv2.rectangle(frame, (x1,y1), (x1+size,y1+size), (255,255,255), 2)
            cv2.putText(frame, f'{label} {conf*100:.1f}%', (20,35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2)
        self.show_frame(frame)
        self.root.after(30, self.update_video)

    def stop(self):
        self.running = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def close(self):
        self.stop()
        self.root.destroy()

if __name__ == '__main__':
    root = tk.Tk()
    App(root)
    root.mainloop()
