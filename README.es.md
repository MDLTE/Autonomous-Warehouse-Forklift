<div align="center">

# 🦾 Montacargas Autónomo de Almacén

### Un montacargas autónomo de tracción diferencial construido sobre ROS 2

[English](README.md) · **Español**

![ROS 2](https://img.shields.io/badge/ROS%202-Humble-22314E?logo=ros&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-111111)
![License](https://img.shields.io/badge/License-MIT-3FB950)

<em>Localización EKF · navegación A*/DWA · pose por ArUco y QR · percepción YOLOv8 · ROS 2 distribuido</em>

<br/>

<img src="docs/media/hero.gif" alt="El robot real llevando un pallet por la arena" width="340"/>

<sub>El robot físico llevando un pallet por la arena del almacén.</sub>

</div>

---

## Resumen

Este es el stack de software completo de un montacargas autónomo de almacén — un robot de tracción diferencial que **recoge un pallet, lee un código QR para conocer su destino, navega a la bahía de carga correcta y deja el pallet**, todo por sí solo.

El robot se localiza con un **Filtro de Kalman Extendido** que fusiona odometría de encoders con detecciones de marcadores ArUco, planea rutas libres de colisión con **A\* + Dynamic Window Approach** sobre LiDAR en vivo, y usa una etapa de percepción con **YOLOv8** para reconocer los logos de las bahías. Todo corre como un sistema **ROS 2** distribuido entre una NVIDIA Jetson a bordo y una laptop de cómputo.

> Desarrollado como proyecto de capstone de ingeniería en el Tecnológico de Monterrey.

---

## ✨ Lo más destacado

| Área | Qué hace |
|------|----------|
| **Localización** | EKF que fusiona odometría de encoders + marcadores ArUco con un modelo de observación rango–bearing, gating de innovación χ², y ruido de medición adaptativo a la distancia sobre un mapa de 11 marcadores |
| **Navegación** | Planeación global A\* sobre occupancy grid + evasión local con DWA manejando **hacia adelante**, con horizonte de predicción adaptativo y un auto-filtro que ignora las propias uñas del montacargas |
| **Pose por QR y recogida** | Decodificador QR (WeChat) con `solvePnP` (IPPE), detección automática de tamaño de marcador (9 cm vs 4.5 cm) y un controlador de alineación dedicado para la inserción |
| **Percepción de bahías** | Detección de logos con YOLOv8 y acumulación de votos; distancia estimada por la altura del bounding box (robusta al ángulo) y proyectada al mapa con la pose del EKF |
| **Coordinación** | Una máquina de estados orquesta toda la misión de pick-and-place y multiplexa los comandos de velocidad entre los controladores de nav, QR y alineación |
| **Interfaz de operador** | Dashboard web (rosbridge + video en vivo) para monitoreo y control manual, accesible por el propio hotspot del robot |

---

## 🧭 Cómo funciona — la misión

```
  ┌──────────┐    ┌──────────────┐    ┌──────────────┐    ┌───────────────┐
  │  NAV GET │ →  │  ALIGN GET   │ →  │   NAV LOGO   │ →  │  ALIGN LOGO   │
  │ Rack/Dock│    │ QR → empresa │    │ ir a bahía   │    │ alinear logo +│
  │          │    │ + recoger    │    │ (por empresa)│    │ dejar pallet  │
  └──────────┘    └──────────────┘    └──────────────┘    └───────────────┘
```

1. **Navegar al origen** — el montacargas va al rack o dock y se acerca al pallet.
2. **Identificar y recoger** — decodifica el QR del pallet para saber la empresa destino (p. ej. *Emezon*, *Walmar*, *Popsi*), se alinea y levanta el pallet.
3. **Navegar al destino** — planea una ruta a la bahía de carga de esa empresa.
4. **Alinear y dejar** — detecta el logo de la bahía con YOLOv8, se alinea con precisión y baja el pallet.

Una máquina de estados (`botoni_master`) dirige esta secuencia y puede pausar, reanudar o saltar entre pasos desde el dashboard o por comando de voz.

---

## 🏗️ Arquitectura del sistema

```mermaid
flowchart TD
    subgraph SENS[" Sensores "]
        CAM[Cámara C920<br/>JPEG comprimido]
        LID[LiDAR 2D]
        ENC[Encoders de rueda]
    end

    subgraph PERC[" Percepción "]
        ARU[aruco_detector<br/>solvePnP · IPPE]
        QRD[qr_detector<br/>WeChat + IPPE]
        LOG[logo_detection<br/>YOLOv8]
    end

    subgraph EST[" Estimación de estado "]
        EKF[poseKalman<br/>EKF · rango–bearing<br/>gating χ²]
    end

    subgraph BRAIN[" Coordinación "]
        FSM[botoni_master<br/>máquina de estados]
    end

    subgraph CTRL[" Planeación y control "]
        NAV[nav_node<br/>A* + DWA]
        QRA[qr_alignment]
        DOR[door_align]
    end

    CAM --> ARU & QRD & LOG
    LID --> NAV
    ENC --> EKF
    ARU --> EKF
    QRD --> EKF & QRA
    LOG --> EKF & DOR
    EKF -->|/odom| FSM
    FSM -->|/fsm_cmd| NAV & QRA & DOR
    NAV & QRA & DOR -->|/cmd_vel · muxeado| BASE[Base del robot]
    FSM -.->|rosbridge| UI[Dashboard web<br/>+ video en vivo]
```

El EKF **es** la fuente de odometría del robot: publica `/odom`, mientras que logos y QR (de posición desconocida) se proyectan al mundo con la estimación actual y se usan para mapear las bahías — nunca contaminan el filtro.

---

## 📦 Paquetes

| Paquete | Rol | Módulos clave |
|---------|-----|---------------|
| **`botoni_main`** | FSM de misión — el cerebro | `botoni_fsm_node.py` |
| **`puzzlebot_ros`** | Localización, percepción y alineación | `poseKalman.py` (EKF), `aruco_detector.py`, `qr_detector.py`, `qr_alignment_node.py`, `door_align.py` |
| **`nav_pkg`** | Navegación global + local | `nav_node_pb.py`, `astar.py`, `dwa.py` |
| **`logo_detection`** | Detección de logos con YOLOv8 | `logo_detection.py` |
| **`slam_pkg`** | Simulación Gazebo (gemelo digital) y mapeo | `sim_nav.launch.py`, `tools/generate_arena.py`, `occupancy_grid.py` (log-odds), `MCL.py` (filtro de partículas), `map_io.py` |
| **`voice_commands`** | Control por voz HMM/MFCC | `voice_node.py` |
| **`botoni_ui`** | Dashboard web | `web_server.py`, `ngrok_node.py` |

---

## 🚀 Puesta en marcha

> Probado en Ubuntu 22.04 + ROS 2 Humble.

```bash
# 1. Clonar dentro de un workspace de ROS 2
mkdir -p ~/ros2_ws && cd ~/ros2_ws
git clone https://github.com/MDLTE/Autonomous-Warehouse-Forklift.git .

# 2. Dependencias de Python
pip install ultralytics opencv-python numpy scipy

# 3. Dependencias de ROS
sudo apt install ros-humble-rosbridge-suite ros-humble-web-video-server

# 4. Compilar
colcon build --symlink-install
source install/setup.bash

# 5. Lanzar todo el stack (robot real)
ros2 launch botoni_main botoni_main.launch.py
```

El script de lanzamiento imprime la URL del dashboard (`http://<ip-del-robot>:5173`) al arrancar.

---

<a id="simulacion"></a>

## 🖥️ Simulación (Gazebo)

Todo el stack de navegación y localización corre en **Gazebo Classic** sobre un **gemelo digital de la arena real**: paredes, estantes, bandas y bahías se generan con las medidas del CAD de la arena, que comparte marco de coordenadas con los ArUco del robot real (coinciden a 1.5 cm o menos). El mundo simulado, el mapa que muestra la navegación y el mapa de landmarks del EKF salen del mismo script, y el A* planea sobre los mismos corredores que el robot real.

![Misión tour en Gazebo: vista 3D, cámara detectando ArUco, mapa del EKF y error en vivo](docs/media/sim_tour.gif)

<sub>Recorrido de cinco metas en Gazebo (4× de velocidad): vista 3D, cámara del robot con los ArUco detectados, trayectoria del EKF (azul) contra odometría (naranja) y el error del EKF en vivo.</sub>

![Arena generada con las medidas del CAD y sus ArUco](docs/media/arena_map.png)

```bash
sudo apt install ros-humble-gazebo-ros-pkgs
colcon build --symlink-install && source install/setup.bash

ros2 launch slam_pkg sim_nav.launch.py                    # recorrido completo
ros2 launch slam_pkg sim_nav.launch.py route:=docks       # visita las tres puertas
ros2 launch slam_pkg sim_nav.launch.py obstacles:=true    # cilindros para probar el DWA
ros2 launch slam_pkg sim_nav.launch.py mission:=false     # metas con clic en el mapa
# una cámara cenital fija ve toda la arena en /top_view/image_raw
```

Qué corre: `aruco_detector_sim` (ArUco + `solvePnP`) → `poseKalmanSim` (EKF, publica `/odom_ekf`) → `nav_node_sim` (A* + DWA con el LiDAR) ← `mission_manager` (secuencia de metas). El ruido de odometría simulado (`odom_noise:=true`, activo por defecto) hace que la odometría se desvíe. Mientras los ArUco dan una pose confiable, la odometría se re-ancla al EKF, así que al perderlos solo acumula error desde la última corrección: naranja = odometría, azul = EKF.

Prueba sin ROS ni Gazebo de los mismos nodos, misión tour con error de odometría simulado: el EKF promedia ~1.4 cm de error, mientras que la odometría sin corregir se desvía más de 1 m. En Gazebo el mismo recorrido promedia ~2.6 cm.

![EKF vs odometría](docs/media/ekf_vs_odometry.png)

Se reproduce con `python3 tools/headless_sim/run_sim.py` (ver [tools/headless_sim](tools/headless_sim/README.md)).

Para regenerar la arena después de editar el mapa o la lista de marcadores: `python3 src/slam_pkg/tools/generate_arena.py --preview`.

> La misión completa de pick-and-place en simulación (`warehouse_demo.launch.py`, pallets con QR y puertas) es **experimental** y todavía no se valida de punta a punta.

---

## 🔩 Hardware

- **Tracción:** base diferencial con uñas al frente (maneja hacia adelante; cámara y uñas van adelante)
- **Uñas:** mecanismo de elevación controlado por un FPGA, comandado desde ROS 2
- **A bordo:** NVIDIA Jetson — drivers de sensores + hotspot Wi-Fi
- **Cómputo:** laptop (GPU RTX) para percepción y navegación
- **Cámara:** Logitech C920, 1280×720, calibrada (intrínsecos + distorsión)
- **Sensado:** LiDAR 2D · encoders de rueda
- **Marcadores:** mapa ArUco `DICT_4X4_50` (96 mm) · códigos QR impresos (9 cm / 4.5 cm)

---

## 🎥 Galería

### Robot real

| Traslado y entrega de pallet (arena de pruebas) | Reconocimiento de puertas con YOLOv8 (cámara del robot) |
|:---:|:---:|
| ![El robot lleva un pallet al estante y lo deja](docs/media/pallet_dropoff.gif) | ![YOLOv8 detectando las puertas](docs/media/perception_yolo.gif) |
| El robot lleva el pallet con QR hasta el estante, lo baja al piso y se retira. | La cámara del robot clasifica cada puerta (camión blanco / amarillo / rojo) con 84–95 % de confianza mientras ve un ArUco. |

### Dashboard del operador

![Dashboard web: cámara, mapa en vivo, estado de la FSM y controles de misión y uñas](docs/media/dashboard.png)

<sub>Dashboard web por rosbridge: cámara del robot, mapa en vivo (ruta A\* / EKF), máquina de estados de la misión, botones de empresa y área, y alturas predefinidas de las uñas. Se muestra en reposo, sin el robot conectado.</sub>

### Simulación — evasión de obstáculos

![Tour con obstáculos en Gazebo: el robot rodea los cilindros con DWA usando el LiDAR](docs/media/sim_obstacles.gif)

<sub>El mismo recorrido con tres cilindros bloqueando los pasillos (4× de velocidad): el DWA los rodea con el LiDAR en vivo y el robot llega a las cinco metas.</sub>

| Tour — vista superior | Tour con obstáculos — vista superior |
|:---:|:---:|
| ![Ruta A* y ruta recorrida, pasillos libres](docs/media/sim_tour_nav.gif) | ![Ruta A* y ruta recorrida con desvíos](docs/media/sim_obstacles_nav.gif) |
| Verde: ruta del A\* a la meta actual · azul: lo que el robot recorrió. | La ruta recorrida rodea cada obstáculo y vuelve a la del A\*. |

Más sobre la arena y el resultado EKF vs odometría en la sección de [Simulación](#simulacion).

---

## 👤 Autor

**Marcelo De La Torre Esquinca** — Ingeniero en Robótica y Sistemas Digitales
[LinkedIn](https://linkedin.com/in/marcelodltorre) · [GitHub](https://github.com/MDLTE)

<sub>Las herramientas de simulación, las pruebas y la documentación se desarrollaron con ayuda de Claude (Anthropic).</sub>

---

<div align="center">
<sub>Bajo licencia MIT — ver <a href="LICENSE">LICENSE</a>.</sub>
</div>
