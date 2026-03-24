import cv2
import os
import numpy as np
from tkinter import *
from tkinter import messagebox
from PIL import Image
import sqlite3
from datetime import datetime
import pyttsx3
import socket

# 🔊 Voice
engine = pyttsx3.init()
engine.setProperty('rate', 150)

def speak(text):
    engine.say(text)
    engine.runAndWait()

# ---------------- GLOBAL ----------------
present_count = 0

# ---------------- DB ----------------
conn = sqlite3.connect('database.db')
cursor = conn.cursor()
cursor.execute("CREATE TABLE IF NOT EXISTS students (id INTEGER, name TEXT)")
conn.commit()

# ---------------- UI ----------------
root = Tk()
root.title("🚀 AI Attendance Dashboard")
root.geometry("1000x650")
root.configure(bg="#0f172a")

sidebar = Frame(root, bg="#020617", width=220)
sidebar.pack(side=LEFT, fill=Y)

Label(sidebar, text="⚡ MENU", bg="#020617", fg="#38bdf8", font=("Arial", 16, "bold")).pack(pady=20)

main_area = Frame(root, bg="#0f172a")
main_area.pack(side=RIGHT, expand=True, fill=BOTH)

Label(main_area, text="Face Recognition System", bg="#0f172a", fg="white",
      font=("Arial", 22, "bold")).pack(pady=15)

# ---------------- STATUS ----------------
status_frame = Frame(main_area, bg="#0f172a")
status_frame.pack()


hostname = socket.gethostname()
ip = socket.gethostbyname(hostname)

Label(status_frame, text=f"💻 Host: {hostname}", fg="#38bdf8", bg="#0f172a").pack(side=LEFT, padx=10)
Label(status_frame, text=f"🌐 IP: {ip}", fg="#22c55e", bg="#0f172a").pack(side=LEFT, padx=10)

# ---------------- INPUT ----------------
card = Frame(main_area, bg="#1e293b")
card.pack(pady=20)

Label(card, text="Student ID", bg="#1e293b", fg="white").grid(row=0, column=0, padx=10, pady=10)
id_entry = Entry(card)
id_entry.grid(row=0, column=1)

Label(card, text="Student Name", bg="#1e293b", fg="white").grid(row=1, column=0, padx=10, pady=10)
name_entry = Entry(card)
name_entry.grid(row=1, column=1)

present_label = Label(main_area, text="✅ Present: 0", bg="#0f172a", fg="#22c55e")
present_label.pack()

# ---------------- CAPTURE ----------------
def capture_images():
    if id_entry.get() == "" or name_entry.get() == "":
        messagebox.showerror("Error", "Enter ID and Name")
        return

    if not os.path.exists("dataset"):
        os.makedirs("dataset")

    cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not cam.isOpened():
        messagebox.showerror("Error", "Camera not working")
        return

    detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    Id = id_entry.get()
    name = name_entry.get()
    count = 0

    while True:
        ret, img = cam.read()
        if not ret:
            break

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            count += 1
            cv2.imwrite(f"dataset/User.{Id}.{count}.jpg", gray[y:y+h, x:x+w])
            cv2.rectangle(img, (x,y), (x+w,y+h), (255,0,0), 2)

        cv2.imshow('Capturing Faces', img)

        if cv2.waitKey(1) == 27 or count >= 50:
            break

    cam.release()
    cv2.destroyAllWindows()

    cursor.execute("INSERT INTO students VALUES (?,?)", (Id, name))
    conn.commit()

    speak("Face captured successfully")

# ---------------- TRAIN ----------------
def train_model():
    path = 'dataset'

    if not os.path.exists(path):
        messagebox.showerror("Error", "No dataset found")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()

    faces = []
    ids = []

    for file in os.listdir(path):
        img = Image.open(os.path.join(path, file)).convert('L')
        img_np = np.array(img, 'uint8')

        id = int(file.split('.')[1])
        faces.append(img_np)
        ids.append(id)

    if len(faces) == 0:
        messagebox.showerror("Error", "No images")
        return

    recognizer.train(faces, np.array(ids))
    recognizer.save("trainer.yml")

    speak("Model trained")
    messagebox.showinfo("Success", "✅ Model Trained Successfully")
# ---------------- RECOGNIZE ----------------
# ---------------- RECOGNIZE ----------------
def recognize_face():
    if not os.path.exists("trainer.yml"):
        messagebox.showerror("Error", "Train model first")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read("trainer.yml")

    cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    recognized_ids = set()

    while True:
        ret, img = cam.read()
        if not ret:
            break

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, 1.2, 5)

        for (x,y,w,h) in faces:
            id, conf = recognizer.predict(gray[y:y+h, x:x+w])

            cursor.execute("SELECT name FROM students WHERE id=?", (id,))
            result = cursor.fetchone()
            name = result[0] if result else "Unknown"

            if id not in recognized_ids:
                mark_attendance(id, name)
                recognized_ids.add(id)

            cv2.putText(img, name, (x,y-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0),2)
            cv2.rectangle(img, (x,y), (x+w,y+h), (0,255,0),2)

        cv2.imshow("Recognizing", img)

        if cv2.waitKey(1) == 27:
            break

    cam.release()
    cv2.destroyAllWindows()
#-------------client----------------
def send_to_server(data):
    try:
        client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        client.connect(("SERVER_IP_HERE", 5000))

        client.send(data.encode())
        response = client.recv(1024).decode()

        print("Server:", response)
        client.close()

    except Exception as e:
        print("Network Error:", e)
# ---------------- ATTENDANCE ----------------
def mark_attendance(id, name):
    file = "attendance.csv"

    now = datetime.now()
    time = now.strftime("%H:%M:%S")
    date = now.strftime("%d-%m-%Y")

    if not os.path.exists(file):
        with open(file, "w") as f:
            f.write("ID,Name,Time,Date\n")

    with open(file, "r+") as f:
        data = f.readlines()
        ids = [line.split(",")[0] for line in data]

        if str(id) not in ids:
            f.write(f"{id},{name},{time},{date}\n")

# ---------------- REPORT ----------------
def open_report():
    if os.path.exists("attendance.csv"):
        os.startfile("attendance.csv")
        messagebox.showinfo("Report", "📊 Attendance Report Opened")
    else:
        messagebox.showerror("Error", "No report found")

# ---------------- SUBMIT ----------------
def submit_attendance():
    global present_count

    if id_entry.get() == "" or name_entry.get() == "":
        messagebox.showerror("Error", "Enter ID & Name")
        return

    file = "attendance.csv"
    if os.path.exists(file):
        with open(file, "r") as f:
            if any(id_entry.get() in line for line in f.readlines()):
                messagebox.showwarning("Warning", "Already Marked!")
                return

    present_count += 1
    present_label.config(text=f"✅ Present: {present_count}")
    present_label.update()

    mark_attendance(id_entry.get(), name_entry.get())

    speak("Attendance submitted")
    messagebox.showinfo("Success", "✅ Attendance Submitted")
def check_internet():
    try:
        socket.create_connection(("8.8.8.8", 53), timeout=3)
        messagebox.showinfo("Network", "✅ Internet Connected")
    except:
        messagebox.showerror("Network", "❌ No Internet")
# ---------------- BUTTONS ----------------
def btn(text, cmd, color):
    return Button(sidebar, text=text, command=cmd, bg=color,
                  fg="black", width=20, pady=10)

btn("📸 Capture", capture_images, "#22c55e").pack(pady=10)
btn("🧠 Train", train_model, "#eab308").pack(pady=10)
btn("🔍 Recognize", recognize_face, "#ef4444").pack(pady=10)
btn("📊 Report", open_report, "#3b82f6").pack(pady=10)
btn("✅ Submit", submit_attendance, "#10b981").pack(pady=10)
btn("🌐 Check Net", check_internet, "#06b6d4").pack(pady=10)
root.mainloop()
