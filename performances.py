# Section 3.7: compare our barcode reader with pyzbar on the whole image database
# Run from the root folder (Projet_Code_Barre)

import time
import random
import numpy as np
import matplotlib.pyplot as plt
import skimage as sk
from PIL import Image
from pyzbar.pyzbar import decode as zbar_decode

from Detection_code_barre.detect_zone_multi_scale import *
from Lecture_code_barre.ean13 import EAN13Codes


# True code of each image (read by eye on the photo)
true_codes = {"barcode0.jpg":    "4902030187590",
              "orange.jpg":      "8425474306953",
              "baguette.jpg":    "3250393456428",
              "beef.jpg":        "2886820047887",
              "can.jpg":         "7613034579102",
              "homographie.jpg": "3760022080530"}

IMG_FOLDER = "./img/"
codes = EAN13Codes(15)
random.seed(0)  # same random rays at each run


# Our method:
def read_ours(path):
    I = plt.imread(path)
    if I.ndim == 3:
        Y = sk.color.rgb2ycbcr(I[:, :, :3])[:, :, 0]
    else:
        Y = I.astype(np.float64)
    detections, pyr, times = multiscale_detection(Y, sigma_g, sigma_t_factor, seuil_D,
                                                  min_compacity, max_compacity,
                                                  min_area_ratio, min_elongation, min_size,
                                                  sigma_noise, margin, codes=codes,
                                                  max_decode_tries=500, plot=False)
    found = []
    for d in detections:
        if d["decoded"] is not None:
            found.append(d["decoded"])
    return found, times["total"]


# pyzbar: returns (list of codes found, time in s)
def read_pyzbar(path):
    img = Image.open(path).convert("L")
    t0 = time.perf_counter()
    results = zbar_decode(img)
    t = time.perf_counter() - t0
    found = []
    for r in results:
        found.append(r.data.decode("ascii")) # bytes to string
    return found, t


# Run both methods on every image
rows = []
for name, true_code in true_codes.items():
    path = IMG_FOLDER + name
    print("Processing", name, "...")

    (ours, t_ours) = read_ours(path)
    (zbar, t_zbar) = read_pyzbar(path)

    ok_ours = true_code in ours
    ok_zbar = true_code in zbar
    rows.append([name, true_code, ours, ok_ours, t_ours, zbar, ok_zbar, t_zbar])


print()
print(f"{'Image':<16} {'True code':<14} | {'Ours':<14} {'OK':<4} {'Time (s)':<9} | {'pyzbar':<14} {'OK':<4} {'Time (s)':<9}")
print("-" * 96)
for (name, true_code, ours, ok_ours, t_ours, zbar, ok_zbar, t_zbar) in rows:
    code_ours = ours[0] if len(ours) > 0 else "-"  # "-" when nothing was read
    code_zbar = zbar[0] if len(zbar) > 0 else "-"
    print(f"{name:<16} {true_code:<14} | {code_ours:<14} {'yes' if ok_ours else 'no':<4} {t_ours:<9.3f} | "
          f"{code_zbar:<14} {'yes' if ok_zbar else 'no':<4} {t_zbar:<9.3f}")


n = len(rows)
n_ours = sum(r[3] for r in rows)
n_zbar = sum(r[6] for r in rows)
mean_ours = np.mean([r[4] for r in rows])
mean_zbar = np.mean([r[7] for r in rows])

print("-" * 96)
print(f"Ours   : {n_ours}/{n} read ({100 * n_ours / n:.0f} %), mean time {mean_ours:.3f} s")
print(f"pyzbar : {n_zbar}/{n} read ({100 * n_zbar / n:.0f} %), mean time {mean_zbar:.4f} s")


# Bar chart for the slides: images read by each method
plt.figure(figsize=(6, 4))
plt.bar(["Notre méthode", "pyzbar"], [n_ours, n_zbar], color=["tab:blue", "tab:orange"])
plt.ylim(0, n)
plt.ylabel("Codes lus correctement")
plt.title(f"Lecture sur {n} images")
plt.savefig("./figures/performances.png")
plt.show()
