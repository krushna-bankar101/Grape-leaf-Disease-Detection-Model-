import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import torch
from PIL import Image, ImageTk

from predict_grapeguard import DEFAULT_CHECKPOINT, load_model, predict_image


class GrapeGuardFrontend:
    def __init__(self, root):
        self.root = root
        self.root.title("GrapeGuard - Leaf Disease Prediction")
        self.root.geometry("760x720")
        self.root.minsize(620, 600)

        self.image_path = None
        self.preview_photo = None
        self.model = None
        self.class_names = None
        self.model_device_name = None

        self.device_name = tk.StringVar(value="CPU")
        self.top_k = tk.StringVar(value="3")
        self.status = tk.StringVar(value="Choose a grape-leaf image to begin.")

        self._build_ui()

    def _build_ui(self):
        main = ttk.Frame(self.root, padding=20)
        main.pack(fill=tk.BOTH, expand=True)

        ttk.Label(
            main,
            text="GrapeGuard",
            font=("Segoe UI", 22, "bold"),
        ).pack(anchor=tk.W)
        ttk.Label(
            main,
            text="Upload a leaf image to see the model's predicted class.",
            font=("Segoe UI", 10),
        ).pack(anchor=tk.W, pady=(2, 16))

        ttk.Button(
            main,
            text="Choose image",
            command=self._choose_image,
        ).pack(anchor=tk.W)

        self.image_name = ttk.Label(
            main,
            text="No image selected",
            wraplength=700,
        )
        self.image_name.pack(anchor=tk.W, pady=(8, 12))

        self.preview = ttk.Label(
            main,
            text="Image preview",
            anchor=tk.CENTER,
            relief=tk.GROOVE,
        )
        self.preview.pack(fill=tk.BOTH, expand=True, pady=(0, 14))

        controls = ttk.Frame(main)
        controls.pack(fill=tk.X, pady=(0, 12))

        ttk.Label(controls, text="Device:").pack(side=tk.LEFT)
        ttk.Combobox(
            controls,
            textvariable=self.device_name,
            values=("CPU", "DirectML"),
            state="readonly",
            width=12,
        ).pack(side=tk.LEFT, padx=(6, 18))

        ttk.Label(controls, text="Top predictions:").pack(side=tk.LEFT)
        ttk.Spinbox(
            controls,
            textvariable=self.top_k,
            from_=1,
            to=7,
            width=5,
        ).pack(side=tk.LEFT, padx=6)

        self.predict_button = ttk.Button(
            controls,
            text="Get prediction",
            command=self._predict,
        )
        self.predict_button.pack(side=tk.RIGHT)

        ttk.Label(
            main,
            textvariable=self.status,
            wraplength=700,
            font=("Segoe UI", 10),
        ).pack(anchor=tk.W, pady=(2, 6))

        self.results = ttk.Label(
            main,
            text="",
            justify=tk.LEFT,
            anchor=tk.W,
            wraplength=700,
            font=("Segoe UI", 11),
        )
        self.results.pack(fill=tk.X, anchor=tk.W, pady=(4, 0))

        ttk.Label(
            main,
            text="Confidence is the model's score, not a medical or agricultural diagnosis.",
            wraplength=700,
            font=("Segoe UI", 8),
        ).pack(anchor=tk.W, pady=(12, 0))

    def _choose_image(self):
        selected = filedialog.askopenfilename(
            title="Choose a leaf image",
            filetypes=[
                (
                    "Image files",
                    "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff",
                ),
                ("All files", "*.*"),
            ],
        )
        if not selected:
            return

        image_path = Path(selected)
        try:
            with Image.open(image_path) as source:
                preview = source.convert("RGB")
                preview.thumbnail((680, 380))
                self.preview_photo = ImageTk.PhotoImage(preview)
        except (OSError, ValueError) as error:
            messagebox.showerror("Could not open image", str(error))
            return

        self.image_path = image_path
        self.image_name.configure(text=str(image_path))
        self.preview.configure(image=self.preview_photo, text="")
        self.results.configure(text="")
        self.status.set("Image ready. Select Get prediction.")

    def _selected_device(self):
        if self.device_name.get() == "DirectML":
            import torch_directml

            return torch_directml.device(0)
        return torch.device("cpu")

    def _predict(self):
        if self.image_path is None:
            messagebox.showinfo("Select an image", "Choose an image first.")
            return

        try:
            top_k = int(self.top_k.get())
            device = self._selected_device()
            selected_device_name = self.device_name.get()

            if self.model is None:
                self.model, self.class_names = load_model(
                    DEFAULT_CHECKPOINT,
                    device,
                )
                self.model_device_name = selected_device_name
            elif self.model_device_name != selected_device_name:
                self.model.to(device)
                self.model.eval()
                self.model_device_name = selected_device_name

            predictions = predict_image(
                model=self.model,
                image_path=self.image_path,
                class_names=self.class_names,
                device=device,
                top_k=top_k,
            )
        except (FileNotFoundError, ImportError, OSError, RuntimeError, ValueError) as error:
            messagebox.showerror("Prediction failed", str(error))
            self.status.set("Prediction failed.")
            return

        lines = [
            f"Prediction: {predictions[0][0]}",
            f"Confidence: {predictions[0][1]:.1%}",
            "",
            "Top predictions:",
        ]
        lines.extend(
            f"  {class_name}: {score:.1%}"
            for class_name, score in predictions
        )
        self.results.configure(text="\n".join(lines))
        self.status.set(f"Prediction complete using {self.device_name.get()}.")


def main():
    root = tk.Tk()
    GrapeGuardFrontend(root)
    root.mainloop()


if __name__ == "__main__":
    main()
