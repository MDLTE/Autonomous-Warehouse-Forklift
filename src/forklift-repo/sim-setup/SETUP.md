# Sim setup, fixes & demo del warehouse

## 1. Arreglos
```bash
# rutas hardcodeadas (nav/voice -> nodos propios)
cp sim-setup/botoni_main.launch.py src/botoni_main/launch/
# + en src/voice_commands/setup.py:  'voice_node = voice_commands.voice_node:main',

bash sim-setup/cleanup_maps.sh     # mapas duplicados
bash sim-setup/fix_wolmar.sh       # nav: agrega Wolmar->D3
bash sim-setup/patch_camera.sh     # camara sim -> 1280x720
```

## 2. Nodos de simulación nuevos
Copia a `puzzlebot_ros/puzzlebot_ros/`:
```bash
cp sim-setup/sim_nodes/qr_detector_sim.py    src/puzzlebot_ros/puzzlebot_ros/
cp sim-setup/sim_nodes/fork_sim.py           src/puzzlebot_ros/puzzlebot_ros/
cp sim-setup/sim_nodes/enc_from_odom_sim.py  src/puzzlebot_ros/puzzlebot_ros/
```
Agrega a `puzzlebot_ros/setup.py` (console_scripts):
```python
'qr_detector_sim   = puzzlebot_ros.qr_detector_sim:main',
'fork_sim          = puzzlebot_ros.fork_sim:main',
'enc_from_odom_sim = puzzlebot_ros.enc_from_odom_sim:main',
```

## 3. Assets del warehouse
```bash
unzip sim-setup/warehouse_assets.zip -d src/slam_pkg/
# (o regenéralos: python3 sim-setup/generate_warehouse.py --out src/slam_pkg)
```

## 4. Build + correr
```bash
colcon build --symlink-install && source install/setup.bash
ros2 launch slam_pkg warehouse_demo.launch.py
```
Maneja todo desde el dashboard web que abre `botoni_ui`.

## Cómo encaja (todo con QR, sin YOLO)

`qr_detector_sim` publica cada QR en **dos** formatos:
- `/qr/detections`   → lo consume `qr_alignment_node` (pickup del pallet, T3)
- `/logo_detections` → lo consume `door_align` (entrega en la puerta, T7), tratando
  el QR como si fuera el logo. El QR va a la **izquierda** de la puerta (lado +X,
  que es la izquierda del robot mirando al sur), con offset 0.245 m = el
  `door_offset_m` que `door_align` ya espera. Así ambos nodos sirven sin tocarse.

Flujo: pallet QR → empresa (Emezon/Wolmar/Popsi) → nav mapea empresa→puerta
(D4/D3/D2) → door QR confirma y alinea → entrega.

## Pendiente de ajuste fino (necesita una pasada de prueba)
- **Remap de `/odom`**: nav y door_align usan la pose del EKF (`/odom_ekf`). Si la
  nav no arranca, prueba sin el remap (odometría directa de Gazebo) para aislar.
- Posiciones de pallets/QR son aproximadas — ajústalas en Gazebo a tu layout real.
