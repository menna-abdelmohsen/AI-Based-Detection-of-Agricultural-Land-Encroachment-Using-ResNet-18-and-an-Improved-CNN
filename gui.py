"""
gui_app.py
Fixed & aligned GUI for Satellite Land-Use Classification
Compatible with:
- inference.py
- train.py models (SimpleCNN / ResNet18Transfer)
"""

import sys
import argparse
import time
import threading
from pathlib import Path

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
from PIL import Image, ImageTk

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import torch
import torch.nn.functional as F
from torchvision import transforms

from models.models import SimpleCNN, ResNet18Transfer

# ──────────────────────────────────────────────
# Classes (MUST match inference.py)
# ──────────────────────────────────────────────
CLASSES = ["agriculture", "urban", "other"]

CLASS_AR = {
    "agriculture": "🌾 أراضي زراعية",
    "urban": "🏗 أراضي حضرية / عمرانية",
    "other": "🏜 أراضي أخرى",
}

CLASS_COLORS = {
    "agriculture": "#3FB950",
    "urban": "#F78166",
    "other": "#79C0FF",
}

# ──────────────────────────────────────────────
# Same transform as inference.py (IMPORTANT)
# ──────────────────────────────────────────────
TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

# ──────────────────────────────────────────────
# Theme
# ──────────────────────────────────────────────
BG = "#0D1117"
BG2 = "#161B22"
BG3 = "#21262D"
TEXT = "#E6EDF3"
TEXT_DIM = "#8B949E"
BORDER = "#30363D"

GREEN = "#3FB950"
BLUE = "#58A6FF"
AMBER = "#E3B341"
RED = "#F85149"


class SatelliteApp(tk.Tk):
    def __init__(self, model_name: str, weights_path: str):
        super().__init__()

        self.title("🛰 Satellite Land-Use Classifier")
        self.geometry("1200x780")
        self.configure(bg=BG)

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = self._load_model(model_name, weights_path)

        self.current_img = None
        self.history = []

        self._build_ui()

    # ──────────────────────────────
    # Load model
    # ──────────────────────────────
    def _load_model(self, name, weights):
        if name.lower() in ("simplecnn", "cnn"):
            model = SimpleCNN()
        else:
            model = ResNet18Transfer()

        state = torch.load(weights, map_location=self.device)
        model.load_state_dict(state)
        model.to(self.device).eval()
        return model

    # ──────────────────────────────
    # UI
    # ──────────────────────────────
    def _build_ui(self):
        self._build_top()
        self._build_body()

    def _build_top(self):
        top = tk.Frame(self, bg=BG2)
        top.pack(fill="x")

        tk.Label(
            top,
            text="🛰 Satellite Land Classification",
            bg=BG2,
            fg=GREEN,
            font=("Courier New", 16, "bold")
        ).pack(side="left", padx=10, pady=10)

        tk.Label(
            top,
            text=f"Device: {self.device.upper()}",
            bg=BG2,
            fg=TEXT_DIM
        ).pack(side="right", padx=10)

    def _build_body(self):
        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True)

        left = tk.Frame(body, bg=BG)
        left.pack(side="left", fill="y", padx=10)

        right = tk.Frame(body, bg=BG)
        right.pack(side="right", fill="both", expand=True)

        # Image box
        self.canvas = tk.Canvas(left, width=320, height=320, bg=BG3, highlightthickness=0)
        self.canvas.pack(pady=10)
        self.canvas.create_text(160, 160, text="Load Image", fill=TEXT_DIM)

        tk.Button(left, text="Browse", command=self._browse).pack(fill="x")
        tk.Button(left, text="Predict", command=self._predict).pack(fill="x")
        tk.Button(left, text="Clear", command=self._clear).pack(fill="x")

        # Result
        self.result_var = tk.StringVar(value="Waiting...")
        tk.Label(right, textvariable=self.result_var,
                 bg=BG, fg=GREEN, font=("Courier New", 18, "bold")).pack(pady=10)

        self.conf_var = tk.StringVar()
        tk.Label(right, textvariable=self.conf_var,
                 bg=BG, fg=AMBER, font=("Courier New", 14)).pack()

        # chart
        self.fig = plt.Figure(figsize=(6, 4), facecolor=BG2)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor(BG3)

        self.canvas_plot = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas_plot.get_tk_widget().pack(fill="both", expand=True)

    # ──────────────────────────────
    # Actions
    # ──────────────────────────────
    def _browse(self):
        path = filedialog.askopenfilename()
        if not path:
            return
        self.current_img = path
        img = Image.open(path).convert("RGB").resize((320, 320))
        self.tk_img = ImageTk.PhotoImage(img)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.tk_img)

    def _predict(self):
        if not self.current_img:
            messagebox.showwarning("No image", "Select image first")
            return

        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        img = Image.open(self.current_img).convert("RGB")
        x = TRANSFORM(img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            out = self.model(x)
            probs = F.softmax(out, dim=1).squeeze().cpu().numpy()

        idx = int(np.argmax(probs))
        cls = CLASSES[idx]
        conf = probs[idx] * 100

        self.history.append(probs)

        self.after(0, lambda: self._update_ui(cls, conf, probs))

    def _update_ui(self, cls, conf, probs):
        self.result_var.set(cls.upper())
        self.conf_var.set(f"{conf:.1f}%")

        self.ax.clear()
        self.ax.bar(CLASSES, probs * 100)
        self.ax.set_ylim(0, 100)
        self.ax.set_title("Prediction")
        self.canvas_plot.draw()

    def _clear(self):
        self.current_img = None
        self.canvas.delete("all")
        self.canvas.create_text(160, 160, text="Load Image", fill=TEXT_DIM)
        self.result_var.set("Waiting...")
        self.conf_var.set("")


# ──────────────────────────────
# Main
# ──────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="resnet18")
    parser.add_argument("--weights", required=True)
    args = parser.parse_args()

    app = SatelliteApp(args.model, args.weights)
    app.mainloop()


if __name__ == "__main__":
    main()
