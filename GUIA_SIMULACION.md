# Guía: correr la simulación del montacargas

## 1. Qué sirve y qué no

### Tus archivos sueltos (`codigoSuelto.zip`)

| Archivo | ¿Se usa? | Comentario |
|---|---|---|
| `aruco_detector_sim.py` | ✅ Sí | Ya estaba en `puzzlebot_ros` (idéntico). Ajuste mínimo de compatibilidad. |
| `poseKalmanSim.py` | ✅ Sí | EKF de la sim. Corregido (ver abajo). |
| `nav_node_sim.py` | ✅ Sí | Navegación de la sim. Tenía 3 bugs que la rompían (ver abajo). |
| `mission_manager.py` | ✅ Sí | Reescrito: se brincaba metas. |
| `mr_cam.launch.py` | ❌ No | Lo reemplaza `sim_nav.launch.py` (el viejo pedía un URDF de turtlebot3 que solo existía en una compu). |
| `bestLogos2.pt` | ❌ No | Modelo YOLO viejo. El robot real usa `bestLogos3.pt` y la sim no usa YOLO. |

### Paquetes del workspace

| Para qué | Qué |
|---|---|
| **Simulación (probada)** | `slam_pkg` (mundo, modelos, `sim_nav.launch.py`, `tools/`) · `nav_pkg`: `nav_node_sim`, `astar`, `dwa` · `puzzlebot_ros`: `aruco_detector_sim`, `poseKalmanSim`, `mission_manager` |
| **Simulación nivel 2 (experimental)** | `warehouse_demo.launch.py` + `qr_detector_sim`, `fork_sim`, `enc_from_odom_sim`: misión completa con pallets y puertas. Nunca se probó de punta a punta. |
| **Solo robot real** | `poseKalman`, `aruco_detector`, `qr_detector`, `qr_alignment_node`, `door_align`, `nav_node_pb`, `logo_detection`, `botoni_main`, `botoni_ui`, `voice_commands` |
| **Viejos, no se usan** (se dejaron) | `nav_node`, `nav_node_simple`, `nav_node_bug2`, `goto_point`, `kalman`, `vel_test`, `lidar_visualize`, `robot_viz`, `dwa_debug` |

## 2. Por qué no jalaba y qué se arregló

1. **Faltaban las paredes.** Los mundos cargaban `model://maps`, un modelo hecho con el editor de Gazebo y guardado en `~/model_editor_models` de una compu. No venía en ningún zip. → `slam_pkg/tools/generate_arena.py` lo **genera con las medidas del CAD** (todo son rectángulos) y pega cada ArUco a la cara de su pared. El mundo, el mapa de `nav_node_sim` (`maps/arena.pgm`) y el mapa del EKF salen del mismo script. `maps/map.pgm`, el mapa SLAM, queda solo para el robot real.
2. **Mapa desfasado.** `nav_node_sim` cargaba el `map.pgm` actual (el de la arena real) con el origen de un mapa de sim que ya no existe. → Origen `(21, 83)`, igual que `nav_node_pb`.
3. **Odometría corrida 35 cm.** `nav_node_sim` le sumaba la posición de arranque a `/odom`, pero Gazebo ya la publica en coordenadas del mundo.
4. **Crash al esquivar.** `dwa.py` del paquete final cambió la firma de `predict_trajectory()`; `nav_node_sim` la llamaba con la vieja → `TypeError` en cuanto aparecía un obstáculo.
5. **EKF con mediciones repetidas.** Reaplicaba la última lista de ArUco en cada ciclo aunque no llegara imagen nueva.
6. **`mission_manager` se brincaba metas** por un `IDLE` viejo justo después de mandar cada meta.
7. **Instalación.** `slam_pkg` no instalaba los ArUco ni los mapas; varios `setup.py` registraban ejecutables cuyo `.py` ya no existía; `botoni_main.launch.py` tenía rutas fijas a `/home/marcelo/...`.

Cada arreglo está en su propio commit (`git log`). El primer commit nuevo guarda **exactamente** cómo me mandaste el workspace.

## 3. Instalar y correr

Ubuntu 22.04 + ROS 2 Humble:

```bash
sudo apt install ros-humble-gazebo-ros-pkgs python3-opencv python3-yaml python3-pil python3-matplotlib
# clónalo en una carpeta NUEVA para no pisar tu ros2_ws actual
git clone https://github.com/MDLTE/Autonomous-Warehouse-Forklift.git ~/forklift_ws
cd ~/forklift_ws
colcon build --symlink-install
source install/setup.bash

ros2 launch slam_pkg sim_nav.launch.py
```

Se abren 5 ventanas: **Gazebo** (vista desde arriba), la **top view** de toda la arena, la **cámara** con los ArUco detectados, el **mapa del EKF** (azul = EKF, naranja = odometría, que se corrige cuando se ven ArUco) y el **mapa de navegación** con la ruta del A*. A los ~10 s el robot arranca la misión.

| Opción | Para qué |
|---|---|
| `route:=docks` | visita las 3 puertas de entrega |
| `loop:=true` | repite la ruta (útil para grabar video) |
| `obstacles:=true` | 3 cilindros en los corredores, para ver el DWA esquivando |
| `mission:=false` | sin misión: das metas con **clic en el mapa de navegación** |
| `use_ekf:=false` | la nav usa la odometría perfecta de Gazebo (para aislar problemas) |
| `odom_noise:=false` | sin ruido de odometría |
| `top_view:=false` | sin la ventana de la cámara cenital (el tópico `/top_view/image_raw` sigue disponible) |
| `gui:=false` / `views:=false` | sin ventana de Gazebo / sin ventanas de OpenCV y matplotlib (más rápido) |

Metas a mano desde otra terminal:

```bash
ros2 topic pub --once /nav_goal std_msgs/String "data: D3"
ros2 topic pub --once /nav_goal_pose geometry_msgs/Point "{x: 2.94, y: 3.14}"
```
Lugares con nombre: `HOME, D2, D3, D4, CONVEYORS, SHELF_R, SHELF_C, SHELF_L, CENTER_TOP, CENTER_BOT`.

## 4. Si algo falla

| Síntoma | Qué revisar |
|---|---|
| Gazebo abre pero sin paredes | `ls install/slam_pkg/share/slam_pkg/models/e80_walls` debe tener `model.sdf`. Si no: `rm -rf build install` y recompila. |
| Faltan ArUco o las paredes no son las del mapa | Otro modelo con el mismo nombre en `~/.gazebo/models` tapa al del repo (Gazebo busca primero ahí). Por eso las paredes se llaman `e80_walls` y no `maps`. |
| Gazebo muy lento | `views:=false`, o baja la cámara a 640×480 en `models/puzzlebot_cam/model.sdf` (los detectores leen `camera_info` y se ajustan solos). |
| El robot no se mueve | `ros2 topic hz /odom_ekf` (lo publica el EKF) y `ros2 topic echo /nav_state`. Prueba con `use_ekf:=false` para aislar. |
| `No path found` | La meta cae fuera de los corredores pintados (`maps/corridors.pgm`); el A* busca el corredor más cercano a 50 cm. |
| No detecta ArUco | Mira la ventana de la cámara. `ros2 topic echo /aruco/detections`. |
| `cv2.aruco` no existe | `pip install opencv-contrib-python` |

Antes de abrir Gazebo puedes revisar cambios en segundos con las pruebas sin ROS: `python3 tools/headless_sim/run_sim.py` (ver `tools/headless_sim/README.md`).

## 5. Si cambias el mapa o los ArUco

Edita las medidas (`arena_boxes`, `CONVEYOR_H`, ...) o `ARUCO_REAL` en `src/slam_pkg/tools/generate_arena.py` y corre:

```bash
python3 src/slam_pkg/tools/generate_arena.py --preview
```
Regenera paredes, `maps/arena.pgm`, `config/aruco_map.yaml` y `worlds/e80.world`. El EKF lee el yaml solo.
