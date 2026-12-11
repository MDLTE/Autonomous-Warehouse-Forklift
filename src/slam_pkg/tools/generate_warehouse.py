#!/usr/bin/env python3
"""
generate_warehouse.py
=====================
Genera los assets de simulacion del warehouse para el mundo e80 (Gazebo Classic).

Sigue el patron de aruco_models/ (que ya sirve): SDF + material script OGRE + PNG.
En sim usamos QR para TODO (pickup y puertas), evitando YOLO/logos reales.

  - pallets con QR (Emezon / Wolmar / Popsi)   -> demo de alineacion QR (pickup)
  - puertas (marco) + QR a la IZQUIERDA          -> demo de entrega (door_align)
  - estantes / racks                              -> reemplazan los cilindros
  - mundo e80_warehouse.world                     -> incluye todo

El QR de cada puerta va a la izquierda del robot (que llega mirando al SUR),
es decir al lado +X (este), con offset 0.245 m = el door_offset_m que door_align
ya espera entre el "logo" y el centro de la puerta. Asi door_align sirve sin tocar.

Uso:  python3 generate_warehouse.py --out ~/ros2_ws/src/slam_pkg
"""

import argparse
import math
import os
import qrcode
from PIL import Image

COMPANIES = ["Emezon", "Wolmar", "Popsi"]   # nombres canonicos (WHITELIST del detector)

# puertas (drop-off) = mismas x que DROPOFF_GOALS de nav_node_pb, pared sur
DOOR_X = {"Emezon": 2.94, "Wolmar": 2.53, "Popsi": 2.03}
DOOR_Y = 0.20                 # pared sur
DOOR_QR_OFFSET = 0.245        # = door_offset_m de door_align (QR a la izquierda)
DOOR_QR_Z = 0.25

# pallets con QR en la zona de pickup (ajustables)
PALLET_POSE = {
    "Emezon": (0.70, 4.20, 0.0),
    "Wolmar": (1.50, 4.20, 0.0),
    "Popsi":  (2.30, 4.20, 0.0),
}

SHELVES = [(0.55, 2.20, 0.0), (0.55, 2.70, 0.0),
           (3.10, 2.20, 0.0), (3.10, 2.70, 0.0), (1.80, 3.30, 0.0)]

TILE = 512


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    print("  +", os.path.relpath(path, OUT_ROOT))


def model_config(name, desc):
    return (f'<?xml version="1.0"?>\n<model>\n  <name>{name}</name>\n'
            f'  <version>1.0</version>\n  <sdf version="1.6">model.sdf</sdf>\n'
            f'  <author><name>auto-generated</name></author>\n'
            f'  <description>{desc}</description>\n</model>\n')


def material_script(name, png):
    return (f"material {name}/Tex\n{{\n    technique\n    {{\n        pass\n"
            f"        {{\n            lighting off\n            texture_unit\n"
            f"            {{\n                texture {png}\n            }}\n"
            f"        }}\n    }}\n}}\n")


def make_qr_png(text, path):
    qr = qrcode.QRCode(version=1, box_size=16, border=4,
                       error_correction=qrcode.constants.ERROR_CORRECT_M)
    qr.add_data(text)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white").convert("RGB")
    img.resize((TILE, TILE), Image.NEAREST).save(path)
    print("  +", os.path.relpath(path, OUT_ROOT))


def qr_panel_model(name, png_name, size_m, desc):
    """Panel delgado en X (normal +-X) con la textura del QR."""
    base = os.path.join(MODELS_DIR, name)
    write(os.path.join(base, "model.config"), model_config(name, desc))
    write(os.path.join(base, "materials", "scripts", f"{name}.material"),
          material_script(name, png_name))
    s = size_m
    sdf = (f'<?xml version="1.0"?>\n<sdf version="1.6">\n  <model name="{name}">\n'
           f'    <static>true</static>\n    <link name="link">\n'
           f'      <visual name="visual">\n'
           f'        <geometry><box><size>0.001 {s} {s}</size></box></geometry>\n'
           f'        <material>\n          <script>\n'
           f'            <uri>model://{name}/materials/scripts</uri>\n'
           f'            <uri>model://{name}/materials/textures</uri>\n'
           f'            <name>{name}/Tex</name>\n          </script>\n'
           f'        </material>\n      </visual>\n    </link>\n  </model>\n</sdf>\n')
    write(os.path.join(base, "model.sdf"), sdf)


def pallet_model(empresa):
    name = f"pallet_{empresa}"
    base = os.path.join(MODELS_DIR, name)
    write(os.path.join(base, "model.config"), model_config(name, f"Pallet con QR {empresa}"))
    sdf = (f'<?xml version="1.0"?>\n<sdf version="1.6">\n  <model name="{name}">\n'
           f'    <static>true</static>\n    <link name="base">\n'
           f'      <visual name="wood">\n'
           f'        <geometry><box><size>0.30 0.30 0.14</size></box></geometry>\n'
           f'        <material><ambient>0.55 0.36 0.18 1</ambient><diffuse>0.6 0.4 0.2 1</diffuse></material>\n'
           f'      </visual>\n'
           f'      <collision name="col"><geometry><box><size>0.30 0.30 0.14</size></box></geometry></collision>\n'
           f'    </link>\n'
           f'    <include>\n      <uri>model://qr_{empresa}</uri>\n'
           f'      <pose>0.155 0 0.18 0 1.5708 0</pose>\n    </include>\n'
           f'  </model>\n</sdf>\n')
    write(os.path.join(base, "model.sdf"), sdf)


def shelf_model():
    name = "warehouse_shelf"
    base = os.path.join(MODELS_DIR, name)
    write(os.path.join(base, "model.config"), model_config(name, "Estante / rack"))
    g = "<material><ambient>0.4 0.4 0.45 1</ambient><diffuse>0.5 0.5 0.55 1</diffuse></material>"
    posts = "".join(
        f'      <visual name="post{i}"><pose>{x} {y} 0.45 0 0 0</pose>'
        f'<geometry><box><size>0.05 0.05 0.9</size></box></geometry>{g}</visual>\n'
        for i, (x, y) in enumerate([(-0.35, -0.18), (0.35, -0.18), (-0.35, 0.18), (0.35, 0.18)]))
    sdf = (f'<?xml version="1.0"?>\n<sdf version="1.6">\n  <model name="{name}">\n'
           f'    <static>true</static>\n    <link name="link">\n{posts}'
           f'      <visual name="shelf_low"><pose>0 0 0.30 0 0 0</pose>'
           f'<geometry><box><size>0.80 0.45 0.04</size></box></geometry>{g}</visual>\n'
           f'      <visual name="shelf_top"><pose>0 0 0.75 0 0 0</pose>'
           f'<geometry><box><size>0.80 0.45 0.04</size></box></geometry>{g}</visual>\n'
           f'      <collision name="col"><pose>0 0 0.45 0 0 0</pose>'
           f'<geometry><box><size>0.80 0.45 0.9</size></box></geometry></collision>\n'
           f'    </link>\n  </model>\n</sdf>\n')
    write(os.path.join(base, "model.sdf"), sdf)


def door_frame_model(empresa):
    """Marco de puerta (sin logo — el QR va aparte, a la izquierda)."""
    name = f"door_{empresa}"
    base = os.path.join(MODELS_DIR, name)
    write(os.path.join(base, "model.config"), model_config(name, f"Marco de puerta {empresa}"))
    d = "<material><ambient>0.25 0.25 0.28 1</ambient><diffuse>0.3 0.3 0.33 1</diffuse></material>"
    sdf = (f'<?xml version="1.0"?>\n<sdf version="1.6">\n  <model name="{name}">\n'
           f'    <static>true</static>\n    <link name="link">\n'
           f'      <visual name="frameL"><pose>-0.45 0 0.5 0 0 0</pose>'
           f'<geometry><box><size>0.08 0.1 1.0</size></box></geometry>{d}</visual>\n'
           f'      <visual name="frameR"><pose>0.45 0 0.5 0 0 0</pose>'
           f'<geometry><box><size>0.08 0.1 1.0</size></box></geometry>{d}</visual>\n'
           f'      <visual name="lintel"><pose>0 0 1.0 0 0 0</pose>'
           f'<geometry><box><size>0.98 0.1 0.12</size></box></geometry>{d}</visual>\n'
           f'      <collision name="col"><pose>0 0 0.5 0 0 0</pose>'
           f'<geometry><box><size>0.98 0.1 1.0</size></box></geometry></collision>\n'
           f'    </link>\n  </model>\n</sdf>\n')
    write(os.path.join(base, "model.sdf"), sdf)


def build_world():
    inc = []

    def include(model, name, x, y, z, roll, pitch, yaw):
        inc.append(f'  <include>\n    <uri>model://{model}</uri>\n'
                   f'    <name>{name}</name>\n'
                   f'    <pose>{x:.4f} {y:.4f} {z:.4f} {roll:.4f} {pitch:.4f} {yaw:.4f}</pose>\n  </include>')

    aruco = {4:(0.0,1.05,0.0,1.5708,0.0), 0:(0.0,3.786,0.0,1.5708,0.0),
             1:(1.61,4.8477,1.5708,0.0,0.0), 2:(3.6558,3.757,0.0,-1.5708,0.0),
             3:(3.6558,1.09,0.0,-1.5708,0.0), 6:(1.2172,2.4993,1.5708,0.0,0.0),
             5:(2.4016,2.4974,1.5708,0.0,0.0), 7:(1.2149,3.5533,-1.5708,0.0,0.0),
             8:(2.3971,3.551,-1.5708,0.0,0.0), 9:(1.3443,1.5081,0.0,-1.5708,0.0),
             10:(2.4016,1.5082,0.0,1.5708,0.0)}
    for mid, (x, y, r, p, yw) in aruco.items():
        include(f"aruco_{mid}", f"aruco_{mid}", x, y, 0.20, r, p, yw)

    for i, (x, y, yw) in enumerate(SHELVES):
        include("warehouse_shelf", f"shelf_{i}", x, y, 0.0, 0, 0, yw)

    for emp, (x, y, yw) in PALLET_POSE.items():
        include(f"pallet_{emp}", f"pallet_{emp}", x, y, 0.07, 0, 0, yw)

    # puerta = marco en door_x + QR a la izquierda del robot (+X, este), mirando al norte
    for emp, dx in DOOR_X.items():
        include(f"door_{emp}", f"door_{emp}", dx, DOOR_Y, 0.0, 0, 0, 0)
        include(f"qr_{emp}", f"doorqr_{emp}",
                dx + DOOR_QR_OFFSET, DOOR_Y, DOOR_QR_Z, 0, 0, 1.5708)

    body = "\n\n".join(inc)
    world = (f'<?xml version="1.0"?>\n<sdf version="1.6">\n<world name="e80_warehouse">\n\n'
             f'  <scene>\n    <shadows>true</shadows>\n    <ambient>0.4 0.4 0.4 1</ambient>\n'
             f'    <background>0.7 0.7 0.7 1</background>\n  </scene>\n\n'
             f'  <include><uri>model://sun</uri></include>\n'
             f'  <include><uri>model://ground_plane</uri></include>\n'
             f'  <include><uri>model://e80_walls</uri><pose>0 0 0 0 0 0</pose></include>\n\n'
             f'{body}\n\n</world>\n</sdf>\n')
    write(os.path.join(OUT_ROOT, "worlds", "e80_warehouse.world"), world)


def main():
    global OUT_ROOT, MODELS_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="slam_pkg")
    args = ap.parse_args()
    OUT_ROOT = os.path.abspath(os.path.expanduser(args.out))
    # junto a los ArUco -> ya en GAZEBO_MODEL_PATH, sin config extra
    MODELS_DIR = os.path.join(OUT_ROOT, "aruco_models")
    print(f"Generando en: {OUT_ROOT}\n")

    print("[1/4] QR (texturas + paneles)")
    for emp in COMPANIES:
        qbase = os.path.join(MODELS_DIR, f"qr_{emp}")
        png = os.path.join(qbase, "materials", "textures", f"qr_{emp}.png")
        os.makedirs(os.path.dirname(png), exist_ok=True)
        make_qr_png(emp, png)
        qr_panel_model(f"qr_{emp}", f"qr_{emp}.png", 0.09, f"QR {emp} (9 cm)")

    print("\n[2/4] pallets")
    for emp in COMPANIES:
        pallet_model(emp)

    print("\n[3/4] estante + marcos de puerta")
    shelf_model()
    for emp in COMPANIES:
        door_frame_model(emp)

    print("\n[4/4] mundo")
    build_world()
    print("\nListo. Rebuild + sube la camara a 1280x720 (patch_camera.sh).")


if __name__ == "__main__":
    main()
