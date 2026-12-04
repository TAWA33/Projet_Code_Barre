# -*- coding: utf-8 -*-

# Script to test the functions of the Lecture_code_barre package
# Run from the root folder (Projet_Code_Barre)

import numpy as np
import matplotlib.pyplot as plt
from Lecture_code_barre.ean13 import EAN13Codes
import Lecture_code_barre.signature as sgn
import Lecture_code_barre.decodage as decode
import Lecture_code_barre.rayons as ray
from skimage.filters import threshold_otsu


# Initialization
U_MAX = 15
codes = EAN13Codes(U_MAX)


# Image and ray (2 clicks)
img = sgn.load_image("./img/barcode0.jpg")
img = sgn.convert_to_gray(img)

plt.figure(1)
plt.imshow(img, cmap='gray', vmin=0, vmax=255)
plt.title("Grey-level image: click the 2 ends of the ray")
# pts = plt.ginput(2, timeout=0)
# (x1, y1), (x2, y2) = pts


# # First signature
# L = np.ceil(np.sqrt((x2 - x1)**2 + (y2 - y1)**2))
# (x_s, y_s, signature) = sgn.signature_extraction(img, x1, y1, x2, y2, L)

# plt.figure(2)
# plt.plot(signature)
# plt.ylim(0, 255)
# plt.title("First signature along the ray")
# plt.xlabel("Sample index")
# plt.ylabel("Intensity")
# plt.savefig('./figures/signature_1.png')

# plt.figure(3)
# plt.imshow(img, cmap='gray', vmin=0, vmax=255)
# plt.plot(x_s, y_s, 'r')
# plt.plot([x1, x2], [y1, y2], 'rx')
# plt.title("Initial ray")
# plt.savefig('./figures/rayon_initial.png')


# # Otsu threshold
# (k, crit) = sgn.otsu_threshold_bis(signature)
# print("Otsu threshold (ours) :", k)
# print("Otsu threshold (skimage) :", threshold_otsu(signature))

# plt.figure(4)
# plt.plot(crit)
# plt.axvline(k, color='r', linestyle='--', label="k = " + str(k))
# plt.title("Otsu criterion")
# plt.xlabel("k (gray level)")
# plt.ylabel("crit(k)")
# plt.legend()
# plt.savefig('./figures/otsu_criterion.png')


# # Binarization and useful ray
# binarized = sgn.binarize_signature(signature, k)
# result = sgn.find_useful_ray(binarized, x_s, y_s)

# if result is None:
#     print("Invalid reading: no black sample on this ray")
# else:
#     (x1_useful, y1_useful, x2_useful, y2_useful, i_first, i_last) = result
#     print("First black sample :", i_first, " Last black sample :", i_last)
#     print("Useful ray : (", x1_useful, ",", y1_useful, ") --> (", x2_useful, ",", y2_useful, ")")

#     plt.figure(5)
#     plt.plot(binarized)
#     plt.axvline(i_first, color='r', linestyle='--', label="first black sample")
#     plt.axvline(i_last, color='g', linestyle='--', label="last black sample")
#     plt.ylim(-0.1, 1.1)
#     plt.title("Binarized signature (black = 0, white = 1)")
#     plt.xlabel("Sample index")
#     plt.ylabel("Value")
#     plt.legend()
#     plt.savefig('./figures/signature_binarized.png')

#     plt.figure(6)
#     plt.imshow(img, cmap='gray', vmin=0, vmax=255)
#     plt.plot(x_s, y_s, 'r', label="initial ray")
#     plt.plot([x1_useful, x2_useful], [y1_useful, y2_useful], 'g', label="useful ray")
#     plt.title("Initial ray and useful ray")
#     plt.legend()
#     plt.savefig('./figures/useful_ray.png')


#     # Second signature (along the useful ray, 95u samples)
#     u = sgn.compute_u(x1_useful, y1_useful, x2_useful, y2_useful)

#     if u is None:
#         print("Invalid reading: barcode too small (useful ray < 95 px)")
#     else:
#         L_2 = 95 * u
#         (x_s2, y_s2, signature_2) = sgn.signature_extraction(img, x1_useful, y1_useful, x2_useful, y2_useful, L_2)
#         binarized_2 = sgn.binarize_signature(signature_2, k)

#         print("u =", u, " L_2 =", L_2)
#         print("Length of the second signature :", len(binarized_2))
#         print("First and last values :", binarized_2[0], binarized_2[-1])

#         plt.figure(7)
#         plt.plot(binarized_2)
#         for b in [3, 45, 50, 92]:
#             plt.axvline(b * u, color='r', linestyle='--')
#         plt.ylim(-0.1, 1.1)
#         plt.title("Second binarized signature (u = " + str(u) + ")")
#         plt.xlabel("Sample index")
#         plt.ylabel("Value")
#         plt.savefig('./figures/signature_2_binarized.png')


#         # Edge count: a correct EAN-13 reading has exactly 58 edges
#         edges = decode.count_edges(binarized_2)
#         print("Edges :", edges)

#         if edges != 58:
#             print("Invalid reading: wrong number of edges")
#         else:
#             # Decoding the 12 digits
#             s_p = decode.extract_partial_signature(binarized_2, u)
#             (digits, families, scores) = decode.decode_digits(s_p, codes, u)
#             print("Digits :", digits)
#             print("Families :", families)
#             print("Scores :", scores)

#             # First digit and control key
#             first_digit = decode.decode_first_digit(families, codes.first_digit)

#             if first_digit is None:
#                 print("Invalid reading: A/B sequence not in ean13 first-digit table")
#             else:
#                 print("First digit =", first_digit)
#                 all_digits = np.insert(digits, 0, first_digit)
#                 control_key = decode.check_control_key(all_digits)
#                 code_str = "".join(str(d) for d in all_digits)

#                 if control_key:
#                     print("Barcode :", code_str, "--> valid")
#                 else:
#                     print("Barcode :", code_str, "--> invalid (control key)")
                    

MAX_TRIES = 5000                                    
RAY_LENGTH = min(img.shape) / 2                    
found = False

for n_try in range(1, MAX_TRIES + 1):
    (x1, y1, x2, y2) = ray.gauche_droite(img, RAY_LENGTH)
    L = np.ceil(np.sqrt((x2 - x1)**2 + (y2 - y1)**2))
    if L < 95:                                     
        continue
    (x_s, y_s, signature) = sgn.signature_extraction(img, x1, y1, x2, y2, L)
    (k, crit) = sgn.otsu_threshold_bis(signature)
    binarized = sgn.binarize_signature(signature, k)
    result = sgn.find_useful_ray(binarized, x_s, y_s)
    if result is None:
        continue                                    
    (x1_useful, y1_useful, x2_useful, y2_useful, i_first, i_last) = result
    u = sgn.compute_u(x1_useful, y1_useful, x2_useful, y2_useful)
    if u is None:
        continue                                   
    L_2 = 95 * u
    (x_s2, y_s2, signature_2) = sgn.signature_extraction(img, x1_useful, y1_useful, x2_useful, y2_useful, L_2)
    binarized_2 = sgn.binarize_signature(signature_2, k)
    if decode.count_edges(binarized_2) != 58:
        continue                                    
    s_p = decode.extract_partial_signature(binarized_2, u)
    (digits, families, scores) = decode.decode_digits(s_p, codes, u)
    first_digit = decode.decode_first_digit(families, codes.first_digit)
    if first_digit is None:
        continue                                    
    all_digits = np.insert(digits, 0, first_digit)
    if decode.check_control_key(all_digits):
        found = True                               
        break

if found:
    code_str = "".join(str(d) for d in all_digits)
    print("Barcode :", code_str, "--> valid after", n_try, "rays")
    print("Families :", families, " Scores :", scores)

    plt.figure(6)                                   # figures drawn ONCE, for the good ray
    plt.imshow(img, cmap='gray', vmin=0, vmax=255)
    plt.plot(x_s, y_s, 'r', label="initial ray")
    plt.plot([x1_useful, x2_useful], [y1_useful, y2_useful], 'g', label="useful ray")
    plt.legend()

    plt.figure(7)
    plt.plot(binarized_2)
    for b in [3, 45, 50, 92]:
        plt.axvline(b * u, color='r', linestyle='--')
    plt.ylim(-0.1, 1.1)
    plt.title("Second binarized signature (u = " + str(u) + ")")
else:
    print("No valid reading after", MAX_TRIES, "rays")

plt.show()
    


plt.show()