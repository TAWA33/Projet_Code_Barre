import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from math import ceil, floor
import skimage as sk
import skimage.measure
import skimage.color
from scipy import signal
import cv2
import time

from Detection_code_barre.convolution import warmup_conv_sep, conv_sep, gauss_1d, dgauss_1d

import Lecture_code_barre.signature as sgn
import Lecture_code_barre.decodage as decode
import Lecture_code_barre.rayons as ray


def plot_channels(channels, titles=None, res_factor=1):
    n = len(channels)
    if titles is None:
        titles = [str(i) for i in range(n)]
    h, w = ceil(n / 2), 2
    plt.figure(figsize=(4 * res_factor * w, 3 * res_factor * h))
    for i in range(n):
        plt.subplot(h, w, i + 1)
        plt.imshow(channels[i], cmap='gray')
        plt.title(titles[i])
    plt.tight_layout()
    plt.show()


def div2_img(img, sigma_noise):
    gx, gy = gauss_1d(sigma_noise[0]), gauss_1d(sigma_noise[1])
    return conv_sep(img, gx / gx.sum(), gy / gy.sum())[::2, ::2]


def build_pyramid(Y, min_size=300, sigma_noise=(0.7, 0.7)):
    pyr = [Y.astype(np.float64)]
    while min(pyr[-1].shape[:2]) > min_size:
        pyr.append(div2_img(pyr[-1], sigma_noise))
    return pyr


def G_x_prime(sigma):
    P = np.arange(floor(-3 * sigma), floor(3 * sigma) + 1)
    X, Y = np.meshgrid(P, P)
    return -X / (2 * np.pi * sigma**4) * np.exp(-(X**2 + Y**2) / (2 * sigma**2))


def G_y_prime(sigma):
    P = np.arange(floor(-3 * sigma), floor(3 * sigma) + 1)
    X, Y = np.meshgrid(P, P)
    return -Y / (2 * np.pi * sigma**4) * np.exp(-(X**2 + Y**2) / (2 * sigma**2))


def G_2D(sigma):
    P = np.arange(floor(-3 * sigma), floor(3 * sigma) + 1)
    X, Y = np.meshgrid(P, P)
    return np.exp(-0.5 * (X**2 + Y**2) / sigma**2)


def compute_gradI(Y, sigma_g):
    g, d = gauss_1d(sigma_g), dgauss_1d(sigma_g)
    I_x = conv_sep(Y, d, g)
    I_y = conv_sep(Y, g, d)
    norm = np.sqrt(I_x**2 + I_y**2)
    eps = 1e-8
    return I_x / (norm + eps), I_y / (norm + eps)


def compute_T(Ix_n, Iy_n, sigma_t):
    g = gauss_1d(sigma_t)
    return (conv_sep(Ix_n * Ix_n, g, g), conv_sep(Ix_n * Iy_n, g, g), conv_sep(Iy_n * Iy_n, g, g))


def consistency_D(Txx, Tyy, Txy, eps=1e-8):
    return np.sqrt((Txx - Tyy)**2 + 4 * Txy**2) / (Txx + Tyy + eps)


def compute_D_bin(Y, sigma_g, sigma_t, seuil_D, plot=False):
    Ix_n, Iy_n = compute_gradI(Y, sigma_g)
    Txx, Txy, Tyy = compute_T(Ix_n, Iy_n, sigma_t)
    D = consistency_D(Txx, Tyy, Txy)
    D_bin = D > seuil_D
    if plot:
        plot_channels([Y, D, D_bin.astype(float)],
                      ["Y", "D", f"D > {seuil_D}"])
    return D_bin, (Txx, Txy, Tyy)


def compute_valid_regions(D_bin, min_compacity, max_compacity, min_area_ratio=0.001, min_elongation=2.0):
    if not D_bin.any():
        return []
    L = sk.measure.label(D_bin)
    props = sk.measure.regionprops(L)
    min_area = min_area_ratio * D_bin.size
    valid = []
    for r in props:
        if r.area < min_area or r.perimeter <= 0:
            continue
        comp = 4 * np.pi * r.area / r.perimeter**2
        if not (min_compacity < comp < max_compacity):
            continue
        if r.axis_minor_length <= 0:
            continue
        if r.axis_major_length / r.axis_minor_length < min_elongation:
            continue
        valid.append(r)
    return valid


def draw_oriented_rect(mask_u8, region, margin=5):
    coords = region.coords  # (row, col)
    pts = np.column_stack((coords[:, 1], coords[:, 0])).astype(np.float32)
    (cx, cy), (w, h), angle = cv2.minAreaRect(pts)
    rect = ((cx, cy), (w + 2 * margin, h + 2 * margin), angle)
    box = cv2.boxPoints(rect).astype(np.int32)
    cv2.fillPoly(mask_u8, [box], 1)


def upscale_mask_u8(mask_u8, shape):
    h, w = shape
    return cv2.resize(mask_u8, (w, h), interpolation=cv2.INTER_NEAREST)


def tensor_orientation(region, T):
    Txx, Txy, Tyy = T
    rows, cols = region.coords[:, 0], region.coords[:, 1]
    a = Txx[rows, cols].mean()
    b = Txy[rows, cols].mean()
    c = Tyy[rows, cols].mean()
    return 0.5 * np.arctan2(2 * b, a - c)

def try_decode_zone(img_gray, zone, codes, max_tries=100, delta_theta=0.35):
    img = img_gray.astype(np.float64)
    if img.max() <= 1.0:
        img = img * 255.0

    for _ in range(max_tries):
        x1, y1, x2, y2 = ray.random_ray_in_zone(img, zone, delta_theta)

        L = np.ceil(np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2))
        if L < 95:
            continue

        x_s, y_s, signature = sgn.signature_extraction(img, x1, y1, x2, y2, L)

        k, _ = sgn.otsu_threshold_bis(signature)
        binarized = sgn.binarize_signature(signature, k)

        result = sgn.find_useful_ray(binarized, x_s, y_s)
        if result is None:
            continue
        x1u, y1u, x2u, y2u, _, _ = result

        u = sgn.compute_u(x1u, y1u, x2u, y2u)
        if u is None:
            continue

        L2 = 95 * u
        _, _, sig2 = sgn.signature_extraction(img, x1u, y1u, x2u, y2u, L2)
        bin2 = sgn.binarize_signature(sig2, k)

        if decode.count_edges(bin2) != 58:
            continue

        s_p = decode.extract_partial_signature(bin2, u)
        digits, families, scores = decode.decode_digits(s_p, codes, u)
        first_digit = decode.decode_first_digit(families, codes.first_digit)
        if first_digit is None:
            continue
        all_digits = np.insert(digits, 0, first_digit)
        if decode.check_control_key(all_digits):
            return "".join(str(d) for d in all_digits)

    return None


def multiscale_detection(Y, sigma_g=3.0, sigma_t_factor=10.0, seuil_D=0.6, min_compacity=0.5, max_compacity=0.8,
                         min_area_ratio=0.001, min_elongation=2.0, min_size=300, sigma_noise=(1, 1), margin=5, 
                         codes=None, max_decode_tries=150, plot=False):

    warmup_conv_sep() 
    t_start = time.perf_counter()
    t_read = 0.0
    pyr = build_pyramid(Y, min_size, sigma_noise)
    print(f"TIME PYRAMID: {time.perf_counter() - t_start} s")
    n = len(pyr)
    detections = []
    mask_u8 = None

    for k in range(n - 1, -1, -1):
        Yk = pyr[k]
        sy = Y.shape[0] / Yk.shape[0]
        sx = Y.shape[1] / Yk.shape[1]

        if mask_u8 is None:
            mask_u8 = np.zeros(Yk.shape, np.uint8)
        else:
            mask_u8 = upscale_mask_u8(mask_u8, Yk.shape)

        sg_k = sigma_g / (2 ** k)
        st_k = min(sigma_t_factor * sg_k, min(Yk.shape) / 10.0)

        D_bin, T = compute_D_bin(Yk, sg_k, st_k, seuil_D, plot=plot)
        D_bin &= (mask_u8 == 0)

        regions = compute_valid_regions(D_bin, min_compacity, max_compacity, 
                                        min_area_ratio, min_elongation) if D_bin.any() else []

        for r in regions:
            r0, c0, r1, c1 = r.bbox
            cy, cx = r.centroid
            det = {
                "level": k,
                "bbox": (r0 * sy, c0 * sx, r1 * sy, c1 * sx),
                "centroid": (cy * sy, cx * sx),
                "theta": tensor_orientation(r, T),
                "length": max(r.axis_major_length, r.axis_minor_length) * sx,
                "width":  min(r.axis_major_length, r.axis_minor_length) * sy }
            
            decoded = None
            if codes is not None:
                t0 = time.perf_counter()
                decoded = try_decode_zone(Y, det, codes, max_tries=max_decode_tries)
                t_read += time.perf_counter() - t0
            det["decoded"] = decoded
            detections.append(det)
            if decoded is not None or codes is None:
                draw_oriented_rect(mask_u8, r, margin=margin)

            if plot:
                print(f"  niveau {k} ({Yk.shape[1]}x{Yk.shape[0]}) : "
                    f"{len(regions)} région(s)")
    t_total = time.perf_counter() - t_start
    times = {"detection": t_total - t_read, "lecture": t_read, "total": t_total}
    return detections, pyr, times


def plot_detections(img, detections, save_path):
    cmap = plt.get_cmap("tab10")
    plt.figure(figsize=(10, 8))
    plt.imshow(img, cmap="gray" if img.ndim == 2 else None)
    ax = plt.gca()
    for det in detections:
        col = cmap(det["level"] % 10)
        r0, c0, r1, c1 = det["bbox"]
        label = f"niv.{det['level']}"
        if det.get("decoded"):
            label += f" — {det['decoded']}"
        ax.add_patch(patches.Rectangle(
            (c0, r0), c1 - c0, r1 - r0,
            linewidth=2, edgecolor=col, facecolor="none", label=label))
        cy, cx = det["centroid"]
        ax.plot(cx, cy, "+", color=col, markersize=12, markeredgewidth=2)
        L = det["length"] / 2
        dx, dy = L * np.cos(det["theta"]), L * np.sin(det["theta"])
        ax.plot([cx - dx, cx + dx], [cy - dy, cy + dy], "-",
                color=col, alpha=0.6, linewidth=1)
    h, l = ax.get_legend_handles_labels()
    uniq = dict(zip(l, h))
    if uniq:
        ax.legend(uniq.values(), uniq.keys(), loc="upper right")
    n_ok = sum(d["decoded"] is not None for d in detections)
    plt.title(f"{n_ok} code(s)-barres décodé(s) sur {len(detections)} zone(s)")
    plt.axis("off")
    if save_path is not None:
        plt.savefig(save_path, dpi=110)
        plt.close()
    else:
        plt.show()

sigma_g = 3.0
sigma_t_factor = 10.0
seuil_D = 0.6
min_compacity = 0.5
max_compacity = 0.8
min_area_ratio = 0.001
min_elongation = 1.0
min_size = 300
sigma_noise = (0.3, 0.3)
margin = 5

# if __name__ == "__main__":
#     start_time = time.time()

#     img_path = "./img/can.jpg"
#     I = plt.imread(img_path)
#     if I.ndim == 3:
#         Y = sk.color.rgb2ycbcr(I[:, :, :3])[:, :, 0]
#     else:
#         Y = I.astype(np.float64)

#     detections, pyr = multiscale_detection(Y, sigma_g, sigma_t_factor, seuil_D,
#                                            min_compacity, max_compacity, 
#                                            min_area_ratio, min_elongation, min_size,
#                                            sigma_noise, margin, max_decode_tries=100, plot=False)

#     dt = time.time() - start_time
#     print(f"Pyramide  : {[p.shape[:2] for p in pyr]}")
#     print(f"Image     : {Y.shape[1]} x {Y.shape[0]}")
#     print(f"Temps     : {dt:.2f} s")
#     print(f"{len(detections)} région(s) détectée(s) :")
#     for d in detections:
#         cy, cx = d["centroid"]
#         print(f"  niveau {d['level']} | centre=({cx:.0f},{cy:.0f}) "
#               f"| angle={np.rad2deg(d['theta']):.1f}° "
#               f"| longueur={d['length']:.0f}px")

#     plot_detections(I, detections)