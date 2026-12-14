# -*- coding: utf-8 -*-

import numpy as np
import random

random.seed(0)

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


def random_ray_in_zone(img, zone, delta_theta):
    cy, cx = zone["centroid"]
    theta = zone["theta"]
    length = zone["length"]
    width = zone["width"]
    h, w = img.shape
    d = random.uniform(-width / 2, width / 2)
    x_c = cx + d * np.cos(theta + np.pi / 2)
    y_c = cy + d * np.sin(theta + np.pi / 2)
    epsilon = random.uniform(-delta_theta, delta_theta)
    alpha = theta + epsilon
    length = random.uniform(0.8, 1.8) * max(length, width)
    x1 = x_c - (length / 2) * np.cos(alpha)
    y1 = y_c - (length / 2) * np.sin(alpha)
    x2 = x_c + (length / 2) * np.cos(alpha)
    y2 = y_c + (length / 2) * np.sin(alpha)

    x1 = np.clip(x1, 0, w - 1);  y1 = np.clip(y1, 0, h - 1)
    x2 = np.clip(x2, 0, w - 1);  y2 = np.clip(y2, 0, h - 1)
    if random.random() < 0.5:
        x1, y1, x2, y2 = x2, y2, x1, y1
    return (x1, y1, x2, y2)
    