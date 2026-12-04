# -*- coding: utf-8 -*-

import numpy as np
import random


def gauche_droite(img, length):
    h, w = img.shape
    xc = random.uniform(0, w)
    yc = random.uniform(0, h)
    theta = random.uniform(0, np.pi)              
    dx = 0.5 * length * np.cos(theta)
    dy = 0.5 * length * np.sin(theta)
    x1 = np.clip(xc - dx, 0, w - 1)
    y1 = np.clip(yc - dy, 0, h - 1)
    x2 = np.clip(xc + dx, 0, w - 1)
    y2 = np.clip(yc + dy, 0, h - 1)
    return (x1, y1, x2, y2)