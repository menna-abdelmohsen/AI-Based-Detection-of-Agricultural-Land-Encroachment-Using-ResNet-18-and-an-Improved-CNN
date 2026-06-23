import sys
from pathlib import Path
import torch
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import filedialog, messagebox
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from models.models import SimpleCNN, ResNet18Transfer
from inference.inference import predict_image

CLASSES = ["agriculture", "urban", "other"]

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])


class App(tk.Tk):
    def __init__(self):
        super().__init__()

        self.title("🛰 Satellite Classifier")
        self.geometry("600x550")
        self.configure(bg="#0f172a")  # dark blue

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = None
        self.image_path = None

        # Title
        tk.Label(self, text="Satellite Classifier",
                 font=("Arial", 20, "bold"),
                 fg="white", bg="#0f172a").pack(pady=10)

        # Buttons
        tk.Button(self, text="📦 Load Model",
                  command=self.load_model,
                  bg="#2563eb", fg="white", width=20).pack(pady=5)

        tk.Button(self, text="🖼 Load Image",
                  command=self.load_img,
                  bg="#10b981", fg="white", width=20).pack(pady=5)

        tk.Button(self, text="🚀 Predict",
                  command=self.predict,
                  bg="#f59e0b", fg="black", width=20).pack(pady=10)

        # Image preview
        self.image_label = tk.Label(self, bg="#0f172a")
        self.image_label.pack(pady=10)

        # Result
        self.result_label = tk.Label(self, text="Result: ---",
                                     font=("Arial", 14),
                                     fg="white", bg="#0f172a")
        self.result_label.pack(pady=10)

    def load_model(self):
        path = filedialog.askopenfilename(filetypes=[("Model files", "*.pth")])
        if not path:
            return

        try:
            model = ResNet18Transfer()
            state = torch.load(path, map_location=self.device)
            model.load_state_dict(state)
            model.to(self.device).eval()

            self.model = model
            messagebox.showinfo("Success", "Model loaded successfully ✅")

        except Exception as e:
            messagebox.showerror("Error", str(e))

    def load_img(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.png *.jpg *.jpeg")])
        if not path:
            return

        self.image_path = path

        img = Image.open(path).resize((200, 200))
        img_tk = ImageTk.PhotoImage(img)

        self.image_label.config(image=img_tk)
        self.image_label.image = img_tk

    def predict(self):
        if self.model is None:
            messagebox.showerror("Error", "Load model first ❗")
            return

        if not self.image_path:
            messagebox.showerror("Error", "Select image first ❗")
            return

        img = Image.open(self.image_path).convert("RGB")
        x = TRANSFORM(img)

        probs = predict_image(self.model, x, self.device)

        pred = CLASSES[probs.argmax()]
        conf = probs.max() * 100

        self.result_label.config(
            text=f"Prediction: {pred} ({conf:.2f}%)"
        )


if __name__ == "__main__":
    app = App()
    app.mainloop()