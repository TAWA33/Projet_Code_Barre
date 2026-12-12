import os
import time
import random
from pathlib import Path
from typing import Literal
import tkinter as tk
from tkinter import filedialog

from Detection_code_barre.detect_zone_multi_scale import *
from Lecture_code_barre.ean13 import EAN13Codes


def selection(mode: Literal["file", "dir"] = "file") -> Path | None:
	root = tk.Tk()
	root.withdraw()
	root.attributes("-topmost", True)

	if mode == "dir":
		resultat = filedialog.askdirectory(title="Choose a repo")
	else:
		resultat = filedialog.askopenfilename(title="Choose a file")

	root.destroy()
	return Path(resultat) if resultat else None

def pipeline(selected_path, save_path=None):
	random.seed(0)
	I = plt.imread(selected_path)
	if I.ndim == 3:
		Y = sk.color.rgb2ycbcr(I[:, :, :3])[:, :, 0]
	else:
		Y = I.astype(np.float64)

	detections, pyr, times = multiscale_detection(Y, sigma_g, sigma_t_factor, seuil_D,
												min_compacity, max_compacity, 
												min_area_ratio, min_elongation, min_size,
												sigma_noise, margin, codes=codes, max_decode_tries=100, plot=False)

	print_results(Y, detections, pyr, times)
	plot_detections(I, detections, save_path=save_path)


def print_results(Y, detections, pyr, times, only_decoded=True):
	print(f"Pyramide  : {[p.shape[:2] for p in pyr]}")
	print(f"Image     : {Y.shape[1]} x {Y.shape[0]}")
	print(f"{len(detections)} région(s) détectée(s) :")
	for d in detections:
		if only_decoded and d["decoded"] != None:
			cy, cx = d["centroid"]
			print(f"  niveau {d['level']} | centre=({cx:.0f},{cy:.0f}) "
					f"| angle={np.rad2deg(d['theta']):.1f}° "
					f"| longueur={d['length']:.0f}px "
					f"| code={d['decoded']}")
	for name, t in times.items():
		print(f"Temps {name:<10}: {t:.3f} s")
   


if __name__ == "__main__":
	DIR_MODE = 1
	IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
	print("============================================================")
	print("\t Welcome in Bar Code detection Interface\t")
	print("============================================================")
	print("Enter 1 (repo) or 2 (file)")
	mode_selected = int(input("Mode: "))
	selected_path = selection("dir" if mode_selected == DIR_MODE else "file")
	print(f"Path selected for barcode lecture: {selected_path}")
	U_MAX = 15
	codes = EAN13Codes(U_MAX)

	if (mode_selected == DIR_MODE):
		folder = selected_path
		files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)

		out_dir = folder / "results"
		out_dir.mkdir(exist_ok=True)
		for idx, path in enumerate(files, 1):
			print(f"\n[{idx}/{len(files)}] {path.name}")
			pipeline(path, save_path=out_dir / f"{path.stem}_detect.png")

	else: 
		pipeline(selected_path=selected_path)
		
