#!/usr/bin/env python3
"""
generate_arena.py
=================
Genera el "gemelo digital" de la arena E80 para Gazebo Classic a partir del
mapa SLAM real (maps/map.pgm):

  1. models/maps/            -> paredes y estantes como cajas estaticas
                                (es el model://maps que incluyen los .world)
  2. config/aruco_map.yaml   -> posicion final de cada ArUco, pegado a la
                                superficie de la pared del mapa. Lo leen
                                poseKalmanSim (EKF) y este mismo script.
  3. worlds/e80.world        -> mundo con suelo, luz, paredes y los ArUco
                                en esas posiciones.

Asi el mapa que usa la navegacion, el mundo de Gazebo y el mapa de
landmarks del EKF salen del MISMO archivo y coinciden por construccion.

Uso (desde la raiz de slam_pkg):
    python3 tools/generate_arena.py            # regenera todo
    python3 tools/generate_arena.py --preview  # ademas guarda arena_preview.png

Convencion de coordenadas (la misma que nav_node_pb del robot real):
    columna = x / res + ORIGIN_COL       fila = y / res + ORIGIN_ROW
    (fila 0 del PGM = y mas chica; el PGM se usa "de cabeza")
"""

import argparse
import math
import os

import cv2
import numpy as np
import yaml

PKG = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

RES = 0.01             # m por pixel del map.pgm
ORIGIN_COL = 21        # celdas  (= origin_x de nav_node_pb / nav_node_sim)
ORIGIN_ROW = 83        # celdas  (= origin_y)

CELL = 0.02            # tamano de celda para las cajas (m)
WALL_H = 0.40          # alto de paredes y estantes (los ArUco van a z=0.20)
MIN_BLOB_PX = 40       # manchas mas chicas que esto son ruido del SLAM
MARKER_Z = 0.20
MARKER_GAP = 0.004     # separacion del panel a la pared (m)

# ArUco de la arena real (poseKalman.py del robot real).
# yaw = hacia donde MIRA la cara del marcador (hacia dentro de la arena).
ARUCO_REAL = {
    4:  (0.0000, 1.046,  0.0),
    0:  (0.0000, 3.835,  0.0),
    1:  (2.0300, 4.863, -math.pi / 2),
    2:  (3.6645, 3.835,  math.pi),
    3:  (3.6645, 1.046,  math.pi),
    6:  (1.2430, 2.505, -math.pi / 2),
    5:  (2.3795, 2.505, -math.pi / 2),
    7:  (1.2430, 3.565,  math.pi / 2),
    8:  (2.3795, 3.565,  math.pi / 2),
    9:  (0.3650, 0.000,  math.pi / 2),
    10: (2.8755, 0.000,  math.pi / 2),
}


# ─────────────────────────────────────────────────────────────────
#  mapa
# ─────────────────────────────────────────────────────────────────

def load_occupancy(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    occ = (img < 128).astype(np.uint8)
    # quita manchas sueltas del SLAM
    n, lab, stats, _ = cv2.connectedComponentsWithStats(occ, connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= MIN_BLOB_PX
    occ = keep[lab].astype(np.uint8)
    # cierra huecos chicos en las paredes
    occ = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return occ


def w2px(x, y):
    return x / RES + ORIGIN_COL, y / RES + ORIGIN_ROW


def px2w(col, row):
    return (col - ORIGIN_COL) * RES, (row - ORIGIN_ROW) * RES


def interior_mask(occ, start=(0.35, 0.35)):
    """Celdas libres alcanzables desde donde arranca el robot (= dentro de la arena)."""
    free = (occ == 0).astype(np.uint8)
    n, lab = cv2.connectedComponents(free, connectivity=4)
    c, r = w2px(*start)
    region = lab[int(round(r)), int(round(c))]
    if region == 0:
        raise RuntimeError('El punto de arranque del robot cae sobre una pared del mapa')
    return lab == region


def in_mask(mask, x, y):
    c, r = w2px(x, y)
    c, r = int(round(c)), int(round(r))
    if not (0 <= r < mask.shape[0] and 0 <= c < mask.shape[1]):
        return False
    return bool(mask[r, c])


def is_occ(occ, x, y):
    c, r = w2px(x, y)
    c, r = int(round(c)), int(round(r))
    if not (0 <= r < occ.shape[0] and 0 <= c < occ.shape[1]):
        return True        # fuera del mapa = pared
    return bool(occ[r, c])


# ─────────────────────────────────────────────────────────────────
#  ArUco: pegar cada marcador a la superficie de su pared
# ─────────────────────────────────────────────────────────────────

def snap_marker(occ, interior, x, y, yaw, search=0.40, step=0.005):
    """Mueve el marcador sobre su normal hasta la frontera pared(atras)->interior(enfrente).
    Devuelve (x, y, yaw, desplazamiento) o None si no hay pared cerca."""
    nx, ny = math.cos(yaw), math.sin(yaw)
    best = None
    s = -search
    while s <= search:
        px, py = x + s * nx, y + s * ny
        front_free = in_mask(interior, px + 0.01 * nx, py + 0.01 * ny)
        behind_wall = is_occ(occ, px - 0.02 * nx, py - 0.02 * ny)
        if front_free and behind_wall and (best is None or abs(s) < abs(best)):
            best = s
        s += step
    if best is None:
        return None
    sx = x + (best + MARKER_GAP) * nx
    sy = y + (best + MARKER_GAP) * ny
    return sx, sy, yaw, best


def add_backing(occ, x, y, yaw, half_w=0.11, thick=0.05):
    """Pone un pedazo de pared detras del panel (donde el SLAM no vio pared)."""
    nx, ny = math.cos(yaw), math.sin(yaw)
    tx, ty = -ny, nx
    for a in np.arange(-half_w, half_w + 1e-9, RES / 2):
        for d in np.arange(MARKER_GAP, MARKER_GAP + thick, RES / 2):
            c, r = w2px(x + a * tx - d * nx, y + a * ty - d * ny)
            c, r = int(round(c)), int(round(r))
            if 0 <= r < occ.shape[0] and 0 <= c < occ.shape[1]:
                occ[r, c] = 1


def carve_in_front(occ, x, y, yaw, half_w=0.09, depth=0.12):
    """Libera las celdas justo enfrente del panel para que nada lo tape."""
    nx, ny = math.cos(yaw), math.sin(yaw)
    tx, ty = -ny, nx
    for a in np.arange(-half_w, half_w + 1e-9, RES / 2):
        for d in np.arange(0.0, depth, RES / 2):
            px, py = x + a * tx + d * nx, y + a * ty + d * ny
            c, r = w2px(px, py)
            c, r = int(round(c)), int(round(r))
            if 0 <= r < occ.shape[0] and 0 <= c < occ.shape[1]:
                occ[r, c] = 0


# ─────────────────────────────────────────────────────────────────
#  paredes -> cajas
# ─────────────────────────────────────────────────────────────────

def to_cells(occ):
    k = int(round(CELL / RES))
    H, W = occ.shape
    Hc, Wc = H // k, W // k
    blocks = occ[:Hc * k, :Wc * k].reshape(Hc, k, Wc, k).mean(axis=(1, 3))
    return blocks >= 0.35, k


def greedy_boxes(cells):
    """Une celdas ocupadas en rectangulos grandes (menos cajas = Gazebo mas rapido)."""
    cells = cells.copy()
    H, W = cells.shape
    boxes = []
    for r in range(H):
        c = 0
        while c < W:
            if not cells[r, c]:
                c += 1
                continue
            c2 = c
            while c2 + 1 < W and cells[r, c2 + 1]:
                c2 += 1
            r2 = r
            while r2 + 1 < H and cells[r2 + 1, c:c2 + 1].all():
                r2 += 1
            cells[r:r2 + 1, c:c2 + 1] = False
            boxes.append((r, c, r2, c2))
            c = c2 + 1
    return boxes


def boxes_to_world(boxes, k):
    out = []
    for r, c, r2, c2 in boxes:
        col0, col1 = c * k, (c2 + 1) * k          # en pixeles del map.pgm
        row0, row1 = r * k, (r2 + 1) * k
        x0, y0 = px2w(col0 - 0.5, row0 - 0.5)
        x1, y1 = px2w(col1 - 0.5, row1 - 0.5)
        out.append(((x0 + x1) / 2, (y0 + y1) / 2, abs(x1 - x0), abs(y1 - y0)))
    return out


# ─────────────────────────────────────────────────────────────────
#  escritura de archivos
# ─────────────────────────────────────────────────────────────────

def write_walls_model(boxes_w, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'model.config'), 'w') as f:
        f.write('<?xml version="1.0"?>\n<model>\n  <name>maps</name>\n'
                '  <version>2.0</version>\n  <sdf version="1.6">model.sdf</sdf>\n'
                '  <author><name>generate_arena.py</name></author>\n'
                '  <description>Paredes y estantes de la arena E80, generados '
                'desde el mapa SLAM real (maps/map.pgm).</description>\n</model>\n')
    parts = ['<?xml version="1.0"?>\n<sdf version="1.6">\n  <model name="maps">\n'
             '    <static>true</static>\n    <link name="walls">\n']
    for i, (cx, cy, sx, sy) in enumerate(boxes_w):
        geo = f'<box><size>{sx:.3f} {sy:.3f} {WALL_H:.3f}</size></box>'
        pose = f'{cx:.4f} {cy:.4f} {WALL_H / 2:.3f} 0 0 0'
        parts.append(
            f'      <collision name="c{i}"><pose>{pose}</pose><geometry>{geo}</geometry></collision>\n'
            f'      <visual name="v{i}"><pose>{pose}</pose><geometry>{geo}</geometry>'
            f'<material><ambient>0.55 0.55 0.6 1</ambient><diffuse>0.7 0.7 0.75 1</diffuse>'
            f'</material></visual>\n')
    parts.append('    </link>\n  </model>\n</sdf>\n')
    with open(os.path.join(out_dir, 'model.sdf'), 'w') as f:
        f.write(''.join(parts))


def marker_rpy(yaw):
    """El panel del ArUco es una caja delgada con la cara en +Z de su frame.
    Roll/pitch/yaw para que esa cara mire hacia 'yaw' en el plano."""
    # primero pitch +90 (cara -> +X), luego yaw alrededor de Z
    return 0.0, math.pi / 2, yaw


def write_aruco_yaml(markers, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = {'frame': 'world (= map de nav_node_pb, origen de celdas 21,83 @ 1 cm)',
            'marker_size_m': 0.15,
            'markers': {int(i): {'x': round(x, 4), 'y': round(y, 4),
                                 'yaw_deg': round(math.degrees(yaw), 1)}
                        for i, (x, y, yaw) in sorted(markers.items())}}
    with open(path, 'w') as f:
        f.write('# Generado por tools/generate_arena.py. No editar a mano:\n'
                '# cambia ARUCO_REAL en el script y vuelve a correrlo.\n')
        yaml.safe_dump(data, f, sort_keys=False)


def write_world(markers, path, name='e80'):
    inc = []
    for i, (x, y, yaw) in sorted(markers.items()):
        r, p, yw = marker_rpy(yaw)
        inc.append(f'    <include>\n      <uri>model://aruco_{i}</uri>\n'
                   f'      <name>aruco_{i}</name>\n'
                   f'      <pose>{x:.4f} {y:.4f} {MARKER_Z:.3f} {r:.6f} {p:.6f} {yw:.6f}</pose>\n'
                   f'    </include>\n')
    world = f'''<?xml version="1.0"?>
<!-- Generado por tools/generate_arena.py -->
<sdf version="1.6">
  <world name="{name}">
    <physics type="ode">
      <real_time_update_rate>1000.0</real_time_update_rate>
      <max_step_size>0.001</max_step_size>
    </physics>
    <scene>
      <shadows>false</shadows>
      <ambient>0.5 0.5 0.5 1</ambient>
      <background>0.7 0.7 0.7 1</background>
    </scene>
    <include><uri>model://sun</uri></include>
    <include><uri>model://ground_plane</uri></include>
    <include>
      <uri>model://maps</uri>
      <pose>0 0 0 0 0 0</pose>
    </include>
{''.join(inc)}  </world>
</sdf>
'''
    with open(path, 'w') as f:
        f.write(world)


def save_preview(occ, boxes_w, markers, path):
    img = cv2.cvtColor((1 - occ) * 255, cv2.COLOR_GRAY2BGR)
    img = (img * 0.35 + 165).astype(np.uint8)
    for cx, cy, sx, sy in boxes_w:
        c0, r0 = w2px(cx - sx / 2, cy - sy / 2)
        c1, r1 = w2px(cx + sx / 2, cy + sy / 2)
        cv2.rectangle(img, (int(c0), int(r0)), (int(c1), int(r1)), (60, 60, 60), -1)
    for i, (x, y, yaw) in markers.items():
        c, r = w2px(x, y)
        p0 = (int(c), int(r))
        p1 = (int(c + 18 * math.cos(yaw)), int(r + 18 * math.sin(yaw)))
        cv2.arrowedLine(img, p0, p1, (0, 0, 255), 2, tipLength=0.35)
        cv2.putText(img, str(i), (p0[0] + 4, p0[1] - 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0, 0, 200), 1, cv2.LINE_AA)
    sc, sr = w2px(0.35, 0.35)
    cv2.circle(img, (int(sc), int(sr)), 6, (200, 0, 200), -1)
    cv2.imwrite(path, cv2.resize(img, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_NEAREST))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--map', default=os.path.join(PKG, 'maps', 'map.pgm'))
    ap.add_argument('--preview', action='store_true')
    a = ap.parse_args()

    occ = load_occupancy(a.map)

    interior = interior_mask(occ)
    markers = {}
    for i, (x, y, yaw) in ARUCO_REAL.items():
        s = snap_marker(occ, interior, x, y, yaw)
        if s is None:
            print(f'  ArUco {i:2d}: sin pared en el mapa -> se le pone soporte en ({x:.3f}, {y:.3f})')
            add_backing(occ, x, y, yaw)
            markers[i] = (x, y, yaw)
        else:
            sx, sy, syaw, d = s
            print(f'  ArUco {i:2d}: ({x:.3f}, {y:.3f}) -> ({sx:.3f}, {sy:.3f})  [{d * 100:+.1f} cm]')
            markers[i] = (sx, sy, syaw)
        carve_in_front(occ, *markers[i])

    cells, k = to_cells(occ)
    boxes_w = boxes_to_world(greedy_boxes(cells), k)
    print(f'  {len(boxes_w)} cajas de pared')

    write_walls_model(boxes_w, os.path.join(PKG, 'models', 'maps'))
    write_aruco_yaml(markers, os.path.join(PKG, 'config', 'aruco_map.yaml'))
    write_world(markers, os.path.join(PKG, 'worlds', 'e80.world'))
    if a.preview:
        save_preview(occ, boxes_w, markers, os.path.join(PKG, 'tools', 'arena_preview.png'))
    print('Listo: models/maps, config/aruco_map.yaml, worlds/e80.world')


if __name__ == '__main__':
    main()
