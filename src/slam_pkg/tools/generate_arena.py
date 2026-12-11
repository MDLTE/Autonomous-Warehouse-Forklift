#!/usr/bin/env python3
"""
generate_arena.py
=================
Genera el "gemelo digital" de la arena E80 para Gazebo Classic a partir de las
medidas del plano CAD (todo son rectangulos):

  1. models/e80_walls/       -> paredes, estantes, bandas y puertas como cajas
                                (es el model://e80_walls que incluyen los
                                .world). No se llama "maps" a proposito:
                                Gazebo busca primero en ~/.gazebo/models y un
                                "maps" viejo ahi tapaba a este.
  2. config/aruco_map.yaml   -> posicion final de cada ArUco, pegado a la cara
                                de su pared. Lo lee poseKalmanSim (EKF).
  3. worlds/e80.world        -> mundo con suelo, luz, paredes y los ArUco
                                en esas posiciones, mas una camara cenital
                                (/top_view/image_raw) que ve toda la arena.
  4. maps/arena.pgm, .yaml   -> el mismo plano como mapa, para nav_node_sim.

El CAD y los ArUco del robot real comparten marco: coinciden a 1.5 cm o menos.
maps/map.pgm (el mapa SLAM, con las deformaciones del LiDAR) y
maps/corridors.pgm (los corredores del A*) son del robot real: aqui no se tocan.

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

RES = 0.01             # m por pixel de los mapas
ORIGIN_COL = 21        # celdas  (= origin_x de nav_node_pb / nav_node_sim)
ORIGIN_ROW = 83        # celdas  (= origin_y)
MAP_SHAPE = (590, 409)  # mismo tamano que map.pgm y corridors.pgm

MARKER_Z = 0.20
MARKER_GAP = 0.002     # separacion del panel a la pared (m)
MARKER_SIZE = 0.15     # lado del panel (m)
WALLS_MODEL = 'e80_walls'

# camara cenital: alta y con poco angulo para que casi no haya perspectiva
TOP_CAM_Z = 12.0
TOP_CAM_MARGIN = 0.15  # m alrededor de la arena
TOP_CAM_H = 960        # px de alto; el ancho sale de la proporcion de la arena

# ─────────────────────────────────────────────────────────────────
#  plano de la arena (m). Interior: x 0..W, y 0..L
# ─────────────────────────────────────────────────────────────────
W, L = 3.658, 4.850
T = 0.015              # grosor de pared
WALL_H = 0.42
SHELF_H = 0.30
DOOR_H = 0.27          # alto del hueco de las puertas; arriba va el dintel
# Bandas: el CAD dice 0.30, pero en la arena real son bajas y no tapan el
# ArUco 1. Tienen que pasar de 0.11, el plano del LiDAR, para que las vea.
CONVEYOR_H = 0.12
BAY_DEPTH = 0.623      # fondo de las bahias de entrega

COLORS = {'wall': (0.88, 0.88, 0.90), 'shelf': (0.62, 0.66, 0.74),
          'conveyor': (0.30, 0.32, 0.36)}

BAYS = [(1.933, 2.293), (2.443, 2.803), (2.953, 3.313)]    # puertas D2, D3, D4
OPENINGS = [(0.600, 1.402)] + BAYS                         # huecos en la pared y=0


def arena_boxes():
    """Lista de cajas (tipo, x0, y0, x1, y1, z0, z1)."""
    b = [('wall', -T, -T, 0.0, L + T, 0.0, WALL_H),
         ('wall', W, -T, W + T, L + T, 0.0, WALL_H),
         ('wall', 0.0, L, W, L + T, 0.0, WALL_H)]
    # pared y=0 con sus huecos y dinteles
    x = 0.0
    for a, c in OPENINGS:
        b.append(('wall', x, -T, a, 0.0, 0.0, WALL_H))
        b.append(('wall', a, -T, c, 0.0, DOOR_H, WALL_H))
        x = c
    b.append(('wall', x, -T, W, 0.0, 0.0, WALL_H))
    # bahias detras de las puertas
    for a, c in BAYS:
        b += [('wall', a - T, -BAY_DEPTH, a, -T, 0.0, WALL_H),
              ('wall', c, -BAY_DEPTH, c + T, -T, 0.0, WALL_H),
              ('wall', a - T, -BAY_DEPTH - T, c + T, -BAY_DEPTH, 0.0, WALL_H)]
    b += [('shelf', x0, y0, x1, y1, 0.0, SHELF_H) for x0, y0, x1, y1 in (
        (0.0, 2.020, 0.1105, 3.200),            # laterales
        (3.5475, 2.020, W, 3.200),
        (1.106, 2.500, 1.327, 3.550),           # centrales (ArUco 5 a 8)
        (2.287, 2.500, 2.508, 3.550),
        (1.3475, 1.400, 2.3975, 1.621))]        # horizontal
    b += [('conveyor', x0, y0, x0 + 0.170, L, 0.0, CONVEYOR_H) for x0, y0 in (
        (0.850, 4.505), (1.120, 4.505), (1.778, 4.505),
        (2.198, 4.389), (2.618, 4.389), (3.038, 4.389))]
    return b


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
#  ArUco: pegar cada marcador a la cara de su pared
# ─────────────────────────────────────────────────────────────────

def snap_marker(boxes, x, y, yaw, search=0.03):
    """Mueve el marcador sobre su normal hasta la cara de la pared (los yaw son
    multiplos de 90 grados). None si no hay pared a menos de `search`."""
    nx, ny = round(math.cos(yaw)), round(math.sin(yaw))
    best = None
    for _, x0, y0, x1, y1, z0, z1 in boxes:
        if not z0 <= MARKER_Z <= z1:
            continue
        if nx:
            d, inside = ((x1 if nx > 0 else x0) - x) * nx, y0 <= y <= y1
        else:
            d, inside = ((y1 if ny > 0 else y0) - y) * ny, x0 <= x <= x1
        if inside and abs(d) <= search and (best is None or d > best):
            best = d
    if best is None:
        return None
    return x + (best + MARKER_GAP) * nx, y + (best + MARKER_GAP) * ny, yaw


def w2px(x, y):
    return int(round(x / RES + ORIGIN_COL)), int(round(y / RES + ORIGIN_ROW))


def rasterize(boxes):
    """Mapa 0 = ocupado, 255 = libre. Los dinteles no cuentan: se pasa por abajo."""
    img = np.full(MAP_SHAPE, 255, np.uint8)
    for _, x0, y0, x1, y1, z0, _ in boxes:
        if z0 == 0.0:
            cv2.rectangle(img, w2px(x0, y0), w2px(x1, y1), 0, -1)
    return img


# ─────────────────────────────────────────────────────────────────
#  escritura de archivos
# ─────────────────────────────────────────────────────────────────

def write_map(img, out_dir):
    cv2.imwrite(os.path.join(out_dir, 'arena.pgm'), img)
    with open(os.path.join(out_dir, 'arena.yaml'), 'w') as f:
        f.write('# Generado por tools/generate_arena.py. No editar a mano.\n')
        yaml.safe_dump({'image': 'arena.pgm', 'resolution': RES,
                        'origin': [-ORIGIN_COL * RES, -ORIGIN_ROW * RES, 0.0],
                        'negate': 0, 'occupied_thresh': 0.65,
                        'free_thresh': 0.196}, f, sort_keys=False)


def write_walls_model(boxes, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'model.config'), 'w') as f:
        f.write('<?xml version="1.0"?>\n<model>\n  <name>e80_walls</name>\n'
                '  <version>3.0</version>\n  <sdf version="1.6">model.sdf</sdf>\n'
                '  <author><name>generate_arena.py</name></author>\n'
                '  <description>Paredes, estantes, bandas y puertas de la arena '
                'E80, con las medidas del plano CAD.</description>\n</model>\n')
    parts = ['<?xml version="1.0"?>\n<sdf version="1.6">\n  <model name="e80_walls">\n'
             '    <static>true</static>\n    <link name="walls">\n']
    for i, (kind, x0, y0, x1, y1, z0, z1) in enumerate(boxes):
        geo = f'<box><size>{x1 - x0:.4f} {y1 - y0:.4f} {z1 - z0:.3f}</size></box>'
        pose = f'{(x0 + x1) / 2:.4f} {(y0 + y1) / 2:.4f} {(z0 + z1) / 2:.3f} 0 0 0'
        rgb = ' '.join(f'{c:.2f}' for c in COLORS[kind])
        parts.append(
            f'      <collision name="c{i}"><pose>{pose}</pose><geometry>{geo}</geometry></collision>\n'
            f'      <visual name="v{i}"><pose>{pose}</pose><geometry>{geo}</geometry>'
            f'<material><ambient>{rgb} 1</ambient><diffuse>{rgb} 1</diffuse>'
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


def arena_bounds(boxes):
    return (min(b[1] for b in boxes), min(b[2] for b in boxes),
            max(b[3] for b in boxes), max(b[4] for b in boxes))


def top_camera_sdf(bounds):
    """Camara fija que ve toda la arena desde arriba (+x a la derecha, +y
    arriba, igual que la ventana del EKF) y pose inicial de la ventana de Gazebo."""
    x0, y0, x1, y1 = bounds
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w, h = x1 - x0 + 2 * TOP_CAM_MARGIN, y1 - y0 + 2 * TOP_CAM_MARGIN
    img_w = int(round(TOP_CAM_H * w / h / 2)) * 2
    # la distancia es al tope de las paredes, que es lo que mas se abre
    fov = 2 * math.atan(w / 2 / (TOP_CAM_Z - WALL_H))
    return f'''    <gui>
      <camera name="user_camera">
        <pose>{cx:.3f} {cy:.3f} 10.5 0 1.5707 1.5708</pose>
      </camera>
    </gui>
    <model name="top_camera">
      <static>true</static>
      <pose>{cx:.3f} {cy:.3f} {TOP_CAM_Z:.2f} 0 1.570796 1.570796</pose>
      <link name="link">
        <sensor type="camera" name="top_camera_sensor">
          <camera>
            <horizontal_fov>{fov:.5f}</horizontal_fov>
            <image><width>{img_w}</width><height>{TOP_CAM_H}</height><format>R8G8B8</format></image>
            <clip><near>0.1</near><far>30</far></clip>
          </camera>
          <always_on>true</always_on>
          <update_rate>15</update_rate>
          <plugin name="top_camera_driver" filename="libgazebo_ros_camera.so">
            <camera_name>top_view</camera_name>
            <frame_name>top_camera</frame_name>
          </plugin>
        </sensor>
      </link>
    </model>
'''


def write_world(markers, bounds, path, name='e80'):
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
      <uri>model://{WALLS_MODEL}</uri>
      <pose>0 0 0 0 0 0</pose>
    </include>
{top_camera_sdf(bounds)}{''.join(inc)}  </world>
</sdf>
'''
    with open(path, 'w') as f:
        f.write(world)


def save_preview(img, markers, path):
    img = cv2.cvtColor(np.where(img == 0, 60, 250).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    for i, (x, y, yaw) in markers.items():
        p0 = w2px(x, y)
        p1 = w2px(x + 0.18 * math.cos(yaw), y + 0.18 * math.sin(yaw))
        cv2.arrowedLine(img, p0, p1, (0, 0, 255), 2, tipLength=0.35)
    cv2.circle(img, w2px(0.35, 0.35), 6, (200, 0, 200), -1)
    img = cv2.resize(img[::-1], None, fx=1.5, fy=1.5, interpolation=cv2.INTER_NEAREST)
    for i, (x, y, yaw) in markers.items():      # +y hacia arriba, como en Gazebo
        c, r = w2px(x + 0.10 * math.cos(yaw) + 0.05, y + 0.10 * math.sin(yaw) + 0.05)
        cv2.putText(img, str(i), (int(c * 1.5), int((MAP_SHAPE[0] - r) * 1.5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 200), 1, cv2.LINE_AA)
    cv2.imwrite(path, img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preview', action='store_true')
    a = ap.parse_args()

    boxes = arena_boxes()
    markers = {}
    for i, (x, y, yaw) in ARUCO_REAL.items():
        m = snap_marker(boxes, x, y, yaw)
        if m is None:
            raise SystemExit(f'ArUco {i}: no hay pared a menos de 3 cm de ({x}, {y})')
        print(f'  ArUco {i:2d}: ({x:.3f}, {y:.3f}) -> ({m[0]:.3f}, {m[1]:.3f})')
        markers[i] = m

    img = rasterize(boxes)
    write_map(img, os.path.join(PKG, 'maps'))
    write_walls_model(boxes, os.path.join(PKG, 'models', WALLS_MODEL))
    write_aruco_yaml(markers, os.path.join(PKG, 'config', 'aruco_map.yaml'))
    write_world(markers, arena_bounds(boxes), os.path.join(PKG, 'worlds', 'e80.world'))
    if a.preview:
        save_preview(img, markers, os.path.join(PKG, 'tools', 'arena_preview.png'))
    print(f'Listo: {len(boxes)} cajas, maps/arena, models/e80_walls, '
          'config/aruco_map.yaml, worlds/e80.world')


if __name__ == '__main__':
    main()
