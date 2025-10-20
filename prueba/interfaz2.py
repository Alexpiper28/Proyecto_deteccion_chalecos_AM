#!/usr/bin/env python3
"""
Aplicación para detección de chalecos de seguridad con YOLO
Versión con interfaz profesional (Tkinter + OpenCV + PIL)
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import cv2
import numpy as np
from PIL import Image, ImageTk
import threading, os, sys
from pathlib import Path
from datetime import datetime

sys.path.append(str(Path(__file__).parent.parent))

try:
    from ultralytics import YOLO
except ImportError:
    messagebox.showerror("Error", "No se pudo importar ultralytics. Instala con:\n\npip install ultralytics")
    sys.exit(1)


class ChalecoApp:
    def __init__(self, root):
        self.root = root
        self.root.title("🔍 Sistema de Detección de Chalecos de Seguridad")
        self.root.geometry("1100x750")
        self.root.configure(bg="#1e272e")

        self.cap = None
        self.model = None
        self.is_running = False
        self.current_frame = None
        self.detection_count = {'sin_chaleco': 0, 'con_chaleco': 0}

        self._configurar_estilo()
        self._crear_interfaz()
        self._cargar_modelo()

    # ===================== ESTILO ==========================
    def _configurar_estilo(self):
        style = ttk.Style()
        style.theme_use("clam")

        style.configure("TLabel", background="#1e272e", foreground="white", font=("Segoe UI", 11))
        style.configure("Header.TLabel", font=("Segoe UI", 18, "bold"), foreground="#00a8ff", background="#1e272e")
        style.configure("SubHeader.TLabel", font=("Segoe UI", 11, "bold"), foreground="#f5f6fa", background="#1e272e")
        style.configure("TButton", font=("Segoe UI", 10, "bold"), padding=6)
        style.configure("Accent.TButton", background="#44bd32", foreground="white")
        style.map("Accent.TButton", background=[("active", "#4cd137")])

    # ===================== INTERFAZ ==========================
    def _crear_interfaz(self):
        # Marco principal dividido
        main_frame = ttk.Frame(self.root, padding=10)
        main_frame.pack(fill="both", expand=True)

        # Panel izquierdo (controles)
        left_frame = ttk.Frame(main_frame)
        left_frame.pack(side="left", fill="y", padx=(0, 10))

        # Panel derecho (video)
        right_frame = ttk.Frame(main_frame)
        right_frame.pack(side="right", fill="both", expand=True)

        # Título principal
        ttk.Label(left_frame, text="Sistema de Detección", style="Header.TLabel").pack(pady=(10, 0))
        ttk.Label(left_frame, text="Chalecos de Seguridad", style="Header.TLabel").pack(pady=(0, 20))

        # Botones
        self.start_btn = ttk.Button(left_frame, text="▶ Iniciar Cámara", style="Accent.TButton", command=self._iniciar_camara)
        self.start_btn.pack(fill="x", pady=5)

        self.stop_btn = ttk.Button(left_frame, text="⏹ Detener", command=self._detener_camara, state="disabled")
        self.stop_btn.pack(fill="x", pady=5)

        self.capture_btn = ttk.Button(left_frame, text="📸 Capturar", command=self._capturar_foto, state="disabled")
        self.capture_btn.pack(fill="x", pady=5)

        self.model_btn = ttk.Button(left_frame, text="📂 Cargar Modelo", command=self._dialogo_cargar_modelo)
        self.model_btn.pack(fill="x", pady=5)

        ttk.Separator(left_frame, orient="horizontal").pack(fill="x", pady=15)

        # Información
        ttk.Label(left_frame, text="Estado del modelo:", style="SubHeader.TLabel").pack(anchor="w")
        self.status_label = ttk.Label(left_frame, text="No cargado", foreground="orange")
        self.status_label.pack(anchor="w", pady=(0, 10))

        ttk.Label(left_frame, text="Última detección:", style="SubHeader.TLabel").pack(anchor="w")
        self.detection_label = ttk.Label(left_frame, text="Esperando...", foreground="lightgray", font=("Segoe UI", 11, "bold"))
        self.detection_label.pack(anchor="w", pady=(0, 5))

        self.confidence_label = ttk.Label(left_frame, text="Confianza: --")
        self.confidence_label.pack(anchor="w", pady=(0, 15))

        # Estadísticas
        ttk.Label(left_frame, text="Estadísticas", style="SubHeader.TLabel").pack(anchor="w")
        self.stats_label = ttk.Label(left_frame, text="Sin detecciones aún")
        self.stats_label.pack(anchor="w", pady=(5, 0))

        # Frame de video
        video_frame = ttk.LabelFrame(right_frame, text="Vista en tiempo real", padding=10)
        video_frame.pack(fill="both", expand=True)

        self.video_label = ttk.Label(video_frame, text="Presiona 'Iniciar Cámara' para comenzar",
                                     foreground="gray", anchor="center", font=("Segoe UI", 12))
        self.video_label.pack(fill="both", expand=True)

    # ===================== CARGA DE MODELO ==========================
    def _cargar_modelo(self):
        try:
            posibles = [
                "modelo_entrenado/chaleco_detection/weights/best.pt",
                "../modelo_entrenado/chaleco_detection/weights/best.pt"
            ]
            modelo_path = next((p for p in posibles if os.path.exists(p)), None)
            if modelo_path:
                self.model = YOLO(modelo_path)
                self.status_label.config(text=f"Modelo cargado: {os.path.basename(modelo_path)}", foreground="#44bd32")
            else:
                self.model = YOLO("yolov8n.pt")
                self.status_label.config(text="Modelo genérico cargado (no específico)", foreground="orange")
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo cargar el modelo:\n{e}")
            self.status_label.config(text="Error al cargar modelo", foreground="red")

    def _dialogo_cargar_modelo(self):
        file_path = filedialog.askopenfilename(title="Seleccionar modelo YOLO", filetypes=[("Modelos .pt", "*.pt")])
        if file_path:
            try:
                self.model = YOLO(file_path)
                self.status_label.config(text=f"Modelo cargado: {os.path.basename(file_path)}", foreground="#44bd32")
            except Exception as e:
                messagebox.showerror("Error", f"No se pudo cargar el modelo:\n{e}")

    # ===================== CÁMARA ==========================
    def _iniciar_camara(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "No se pudo acceder a la cámara.")
            return

        self.is_running = True
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.capture_btn.config(state="normal")

        threading.Thread(target=self._loop_deteccion, daemon=True).start()

    def _detener_camara(self):
        self.is_running = False
        if self.cap:
            self.cap.release()
        self.video_label.config(image='', text="Cámara detenida.")
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        self.capture_btn.config(state="disabled")

    def _loop_deteccion(self):
        while self.is_running:
            ret, frame = self.cap.read()
            if not ret:
                break

            if self.model:
                results = self.model(frame, verbose=False)
                annotated = results[0].plot()

                if len(results[0].boxes) > 0:
                    box = results[0].boxes[0]
                    conf = float(box.conf[0])
                    cls = int(box.cls[0])
                    names = list(results[0].names.values())
                    nombre = names[cls] if cls < len(names) else f"Clase {cls}"

                    if "chaleco" in nombre.lower():
                        color = "green"
                    elif "sin" in nombre.lower():
                        color = "red"
                    else:
                        color = "yellow"

                    if nombre in self.detection_count:
                        self.detection_count[nombre] += 1

                    self.root.after(0, lambda: self._actualizar_info(nombre, conf, color))
                else:
                    self.root.after(0, lambda: self._actualizar_info("Sin detección", 0, "gray"))

                self.current_frame = annotated
            else:
                self.current_frame = frame

            self.root.after(0, self._actualizar_video)

    def _actualizar_video(self):
        if self.current_frame is not None:
            frame = cv2.cvtColor(self.current_frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (850, 600))
            im = Image.fromarray(frame)
            imgtk = ImageTk.PhotoImage(image=im)
            self.video_label.config(image=imgtk, text='')
            self.video_label.image = imgtk

    def _actualizar_info(self, nombre, conf, color):
        self.detection_label.config(text=f"{nombre}", foreground=color)
        if conf > 0:
            self.confidence_label.config(text=f"Confianza: {conf:.2f}")
        else:
            self.confidence_label.config(text="Confianza: --")

        stats = f"Con chaleco: {self.detection_count['con_chaleco']} | Sin chaleco: {self.detection_count['sin_chaleco']}"
        self.stats_label.config(text=stats)

    # ===================== CAPTURA ==========================
    def _capturar_foto(self):
        if self.current_frame is None:
            messagebox.showwarning("Atención", "No hay imagen disponible para capturar.")
            return
        os.makedirs("capturas", exist_ok=True)
        filename = f"capturas/captura_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        cv2.imwrite(filename, self.current_frame)
        messagebox.showinfo("Éxito", f"Foto guardada en:\n{filename}")


def main():
    root = tk.Tk()
    app = ChalecoApp(root)

    def al_cerrar():
        if app.is_running:
            app._detener_camara()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", al_cerrar)
    root.mainloop()


if __name__ == "__main__":
    main()
