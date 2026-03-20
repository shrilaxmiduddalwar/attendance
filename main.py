import cv2
import os
import numpy as np
from tkinter import *
from tkinter import messagebox
from PIL import Image
import sqlite3
import pandas as pd
from datetime import datetime
import webbrowser

# ---------------- DB ----------------
conn = sqlite3.connect('database.db')
cursor = conn.cursor()
cursor.execute("CREATE TABLE IF NOT EXISTS students (id INTEGER, name TEXT)")
conn.commit()

# ---------------- GUI ----------------
root = Tk()
root.title("Face Recognition Attendance System")
root.geometry("500x500")

Label(root, text="Student ID").pack()
id_entry = Entry(root)
id_entry.pack()

Label(root, text="Student Name").pack()
name_entry = Entry(root)
name_entry.pack()

# ---------------- CAPTURE ----------------
def capture_images():
    if id_entry.get() == "" or name_entry.get() == "":
        messagebox.showerror("Error", "Enter ID and Name")
        return

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    user_id = int(id_entry.get())
    name = name_entry.get()

    cursor.execute("INSERT INTO students VALUES (?,?)", (user_id, name))
    conn.commit()

    count = 0
    os.makedirs("dataset", exist_ok=True)

    while True:
        ret, img = cam.read()
        if not ret:
            break

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x,y,w,h) in faces:
            count += 1
            cv2.imwrite(f"dataset/User.{user_id}.{count}.jpg", gray[y:y+h, x:x+w])
            cv2.rectangle(img,(x,y),(x+w,y+h),(0,255,0),2)

        cv2.imshow('Capturing Faces', img)

        if count >= 50 or cv2.waitKey(1) == 27:
            break

    cam.release()
    cv2.destroyAllWindows()
    messagebox.showinfo("Success", "Images Captured")

# ---------------- TRAIN ----------------
def train_model():
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    path = 'dataset'

    faces = []
    ids = []

    if not os.path.exists(path):
        messagebox.showerror("Error", "No dataset found")
        return

    for file in os.listdir(path):
        img = Image.open(os.path.join(path, file)).convert('L')
        img_np = np.array(img, 'uint8')

        user_id = int(file.split('.')[1])
        faces.append(img_np)
        ids.append(user_id)

    recognizer.train(faces, np.array(ids))
    recognizer.save('trainer.yml')

    messagebox.showinfo("Success", "Model Trained")

# ---------------- ATTENDANCE ----------------
def mark_attendance(user_id, name, img):
    today = datetime.now().strftime("%Y-%m-%d")
    time = datetime.now().strftime("%H:%M:%S")
    day = datetime.now().strftime("%A")

    folder = "attendance"
    os.makedirs(folder, exist_ok=True)

    file = f"{folder}/{today}.csv"

    if not os.path.exists(file):
        df = pd.DataFrame(columns=["ID","Name","Date","Time","Day","Image"])
        df.to_csv(file, index=False)

    df = pd.read_csv(file)

    if ((df["ID"] == int(user_id))).any():
        return

    img_path = f"{folder}/{user_id}_{time.replace(':','-')}.jpg"
    cv2.imwrite(img_path, img)

    new_row = {
        "ID": int(user_id),
        "Name": name,
        "Date": today,
        "Time": time,
        "Day": day,
        "Image": img_path
    }

    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    df.to_csv(file, index=False)

# ---------------- RECOGNIZE ----------------
def recognize():
    if not os.path.exists("trainer.yml"):
        messagebox.showerror("Error", "Train model first")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read('trainer.yml')

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    while True:
        ret, img = cam.read()
        if not ret:
            break

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x,y,w,h) in faces:
            user_id, conf = recognizer.predict(gray[y:y+h, x:x+w])

            cursor.execute("SELECT name FROM students WHERE id=?", (user_id,))
            result = cursor.fetchone()

            if result and conf < 60:
                name = result[0]
                face_img = img[y:y+h, x:x+w]
                mark_attendance(user_id, name, face_img)
                text = f"{name}"
            else:
                text = "Unknown"

            cv2.putText(img, text, (x,y-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
            cv2.rectangle(img,(x,y),(x+w,y+h),(0,255,0),2)

        cv2.imshow("Recognizing", img)

        if cv2.waitKey(1) == 27:
            break

    cam.release()
    cv2.destroyAllWindows()

# ---------------- REPORT ----------------
def today_report():
    today = datetime.now().strftime("%Y-%m-%d")
    file = f"attendance/{today}.csv"

    if not os.path.exists(file):
        messagebox.showinfo("Report", "No attendance today")
        return

    df = pd.read_csv(file)

    html_file = f"attendance/{today}.html"

    html_content = f"""
    <html>
    <body>
    <h2>Attendance Report - {today}</h2>
    <table border="1">
    <tr>
    <th>ID</th><th>Name</th><th>Date</th><th>Time</th><th>Day</th><th>Image</th>
    </tr>
    """

    for _, row in df.iterrows():
        html_content += f"""
        <tr>
        <td>{row['ID']}</td>
        <td>{row['Name']}</td>
        <td>{row['Date']}</td>
        <td>{row['Time']}</td>
        <td>{row['Day']}</td>
        <td><img src="{row['Image']}" width="100"></td>
        </tr>
        """

    html_content += "</table></body></html>"

    with open(html_file, "w") as f:
        f.write(html_content)

    webbrowser.open(html_file)

    messagebox.showinfo("Report", "Report Generated")

# ---------------- BUTTONS ----------------
Button(root, text="Capture Faces", command=capture_images).pack(pady=10)
Button(root, text="Train Model", command=train_model).pack(pady=10)
Button(root, text="Recognize Face", command=recognize).pack(pady=10)
Button(root, text="Today Report", command=today_report).pack(pady=10)

root.mainloop()