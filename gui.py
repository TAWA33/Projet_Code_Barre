# gui_barcode.py  (version simplifiée)
import io
import threading
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image, ImageTk
import skimage as sk

from Detection_code_barre.detect_zone_multi_scale import (
    multiscale_detection,
    sigma_g, sigma_t_factor, seuil_D,
    min_compacity, max_compacity,
    min_area_ratio, min_elongation,
    min_size, sigma_noise, margin,
)
from Detection_code_barre.convolution import warmup_conv_sep
from Lecture_code_barre.ean13 import EAN13Codes


C_BG        = "#F8FAFC"
C_PANEL     = "#FFFFFF"
C_BORDER    = "#E2E8F0"
C_ACCENT    = "#2563EB"
C_ACCENT_HO = "#1D4ED8"
C_SUCCESS   = "#10B981"
C_ERROR     = "#EF4444"
C_NEUTRAL   = "#94A3B8"
C_TEXT      = "#1F2937"
C_MUTED     = "#64748B"

MAX_DISPLAY_SIZE = (800, 800)


def render_detection(img, detections):
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(img, cmap="gray" if img.ndim == 2 else None)
    cmap = plt.get_cmap("tab10")
    has_label = False

    for det in detections:
        if not det.get("decoded"):
            continue
        col = cmap(det["level"] % 10)
        r0, c0, r1, c1 = det["bbox"]

        lvl = det["level"]
        suffix = " (orig.)" if lvl == 0 else f" (//{2 ** lvl})"
        label = f"Niv. {lvl}{suffix} — {det['decoded']}"

        ax.add_patch(patches.Rectangle(
            (c0, r0), c1 - c0, r1 - r0,
            linewidth=2.5, edgecolor=col, facecolor="none",
            label=label))
        has_label = True

        cy, cx = det["centroid"]
        ax.plot(cx, cy, "+", color=col, markersize=14, markeredgewidth=2.5)
        L = det["length"] / 2
        dx, dy = L * np.cos(det["theta"]), L * np.sin(det["theta"])
        ax.plot([cx - dx, cx + dx], [cy - dy, cy + dy], "-",
                color=col, alpha=0.8, linewidth=2)

    if has_label:
        ax.legend(
            loc="upper right", fontsize=9, framealpha=0.92,
            title="Détections", title_fontsize=10,
        )

    ax.axis("off")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf)


def array_to_pil(arr):
    if arr.dtype != np.uint8:
        arr = (arr * 255).astype(np.uint8) if arr.max() <= 1.0 else arr.astype(np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    return Image.fromarray(arr)


class BarcodeGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Détection de code-barres EAN-13")
        self.root.geometry("1000x900")
        self.root.minsize(800, 700)

        warmup_conv_sep()
        self.codes = EAN13Codes(15)

        # --- Barre supérieure ---
        top = tk.Frame(root, pady=10)
        top.pack(side=tk.TOP, fill=tk.X, padx=10)

        self.btn_select = tk.Button(top, text="Choisir une image…", font=("TkDefaultFont", 11, "bold"), command=self.select_image, padx=12, pady=6)
        self.btn_select.pack(side=tk.LEFT)

        self.lbl_status = tk.Label(top, text="Aucune image sélectionnée", anchor="w")
        self.lbl_status.pack(side=tk.LEFT, padx=15)

        # --- Panneau image ---
        self.lbl_image = tk.Label(root, bg=C_BORDER, relief=tk.SUNKEN, borderwidth=1)
        self.lbl_image.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=5)

        # --- Bandeau résultat (vert/rouge) ---
        self.lbl_info = tk.Label(root, text="", anchor="center", justify=tk.CENTER, font=("TkDefaultFont", 12, "bold"), fg=C_MUTED, pady=10)
        self.lbl_info.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=10)

    def select_image(self):
        path = filedialog.askopenfilename(
            title="Choisir une image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp"), ("Tous les fichiers", "*.*")])
        if not path:
            return

        self.btn_select.config(state=tk.DISABLED)
        self.lbl_status.config(text=f"Traitement… {Path(path).name}")
        self.lbl_info.config(text="Analyse en cours…", fg="gray")

        threading.Thread(target=self._process_image, args=(path,), daemon=True).start()

    def _process_image(self, path):
        try:
            I = plt.imread(path)
            if I.ndim == 3:
                Y = sk.color.rgb2ycbcr(I[:, :, :3])[:, :, 0]
            else:
                Y = I.astype(np.float64)

            detections, pyr, times = multiscale_detection(
                Y, sigma_g, sigma_t_factor, seuil_D,
                min_compacity, max_compacity,
                min_area_ratio, min_elongation, min_size,
                sigma_noise, margin,
                codes=self.codes, max_decode_tries=500, plot=False,
            )
            self.root.after(0, self._update_display, path, I, detections, times)

        except Exception as e:
            self.root.after(0, self._show_error, path, str(e))

    def _update_display(self, path, I, detections, times):
        decoded = [d["decoded"] for d in detections if d.get("decoded")]

        if decoded:
            # ── Cas DÉTECTÉ ──
            self._display_pil(render_detection(I, detections), self.lbl_image)
            self.lbl_info.config(
                text=(f"Code(s) détecté(s) : {', '.join(decoded)}\n"
                      f"Détection : {times['detection']:.3f} s   |   "
                      f"Lecture : {times['lecture']:.3f} s   |   "
                      f"Total : {times['total']:.3f} s"),
                fg=C_SUCCESS,
            )
            self.lbl_status.config(text=f"Détecté : {Path(path).name}")
        else:
            # ── Cas NON DÉTECTÉ ──
            self._display_pil(array_to_pil(I), self.lbl_image)
            self.lbl_info.config(
                text=(f"Aucun code-barres détecté\n"
                      f"Détection : {times['detection']:.3f} s   |   "
                      f"Lecture : {times['lecture']:.3f} s   |   "
                      f"Total : {times['total']:.3f} s"),
                fg=C_ERROR,
            )
            self.lbl_status.config(text=f"Non détecté : {Path(path).name}")

        self.btn_select.config(state=tk.NORMAL)

    def _show_error(self, path, msg):
        self.lbl_status.config(text=f"Erreur : {Path(path).name}")
        self.lbl_info.config(text=f"Erreur : {msg}", fg=C_ERROR)
        self.btn_select.config(state=tk.NORMAL)
        messagebox.showerror("Erreur", msg)

    def _display_pil(self, pil, label):
        img = pil.copy()
        img.thumbnail(MAX_DISPLAY_SIZE, Image.LANCZOS)
        photo = ImageTk.PhotoImage(img)
        label.config(image=photo)
        label.image = photo


if __name__ == "__main__":
    root = tk.Tk()
    app = BarcodeGUI(root)
    root.mainloop()