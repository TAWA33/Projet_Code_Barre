import os
import time
from pathlib import Path
from typing import Literal
import tkinter as tk
from tkinter import filedialog

from Detection_code_barre.detect_zone_multi_scale import *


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



if __name__ == "__main__":
    DIR_MODE = 1
    print("============================================================")
    print("\t Welcome in Bar Code detection Interface\t")
    print("============================================================")
    print("Enter 1 (repo) or 2 (file)")
    mode_selected = int(input("Mode: "))
    selected_path = selection("dir" if mode_selected == DIR_MODE else "file")
    print(f"Path selected for barcode lecture: {selected_path}")

    if (mode_selected == DIR_MODE):
       pass
    else: 
        I = plt.imread(selected_path)
        if I.ndim == 3:
            Y = sk.color.rgb2ycbcr(I[:, :, :3])[:, :, 0]
        else:
            Y = I.astype(np.float64)

        detections, pyr = multiscale_detection(Y, sigma_g, sigma_t_factor, seuil_D,
                                                   min_compacity, max_compacity, 
                                                   min_area_ratio, min_elongation, min_size,
                                                   sigma_noise, margin, plot=False)


        print(f"Pyramide  : {[p.shape[:2] for p in pyr]}")
        print(f"Image     : {Y.shape[1]} x {Y.shape[0]}")
        print(f"{len(detections)} région(s) détectée(s) :")
        for d in detections:
            cy, cx = d["centroid"]
            print(f"  niveau {d['level']} | centre=({cx:.0f},{cy:.0f}) "
                    f"| angle={np.rad2deg(d['theta']):.1f}° "
                    f"| longueur={d['length']:.0f}px")
    
        plot_detections(I, detections)
        