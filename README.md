<div align="center">

# 🦾 Autonomous Warehouse Forklift

### A fully autonomous differential-drive forklift built on ROS 2

**English** · [Español](README.es.md)

![ROS 2](https://img.shields.io/badge/ROS%202-Humble-22314E?logo=ros&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-111111)
![License](https://img.shields.io/badge/License-MIT-3FB950)

<em>EKF localization · A*/DWA navigation · ArUco &amp; QR pose estimation · YOLOv8 perception · distributed ROS 2</em>

<br/>

<img src="docs/media/hero.gif" alt="The real robot carrying a pallet across the arena" width="340"/>

<sub>The physical robot carrying a pallet through the warehouse arena.</sub>

</div>

---

## Overview

This is the full software stack for an autonomous warehouse forklift — a differential-drive robot that **picks up a pallet, reads a QR code to learn its destination, drives to the right loading bay, and drops the pallet off**, all on its own.

The robot localizes itself with an **Extended Kalman Filter** that fuses wheel odometry with ArUco landmark detections, plans collision-free paths with **A\* + Dynamic Window Approach** on live LiDAR, and uses a **YOLOv8** perception stack to recognize bay-door logos. Everything runs as a distributed **ROS 2** system split across an onboard NVIDIA Jetson and a compute laptop.

> Built as an engineering capstone project at Tecnológico de Monterrey.

---

## ✨ Highlights

| Area | What it does |
|------|--------------|
| **Localization** | EKF fusing encoder odometry + ArUco landmarks with a range–bearing observation model, χ² innovation gating, and distance-adaptive measurement noise over an 11-marker map |
| **Navigation** | A\* global planning on an occupancy grid + DWA local obstacle avoidance driving **forward**, with an adaptive prediction horizon and a self-filter that ignores the forklift's own forks |
| **QR pose & pallet pickup** | WeChat QR decoder with `solvePnP` (IPPE), automatic marker-size detection (9 cm vs 4.5 cm), and a dedicated alignment controller for insertion |
| **Bay-door perception** | YOLOv8 logo detection with vote accumulation; distance estimated from bounding-box height (robust to viewing angle) and projected to the map via the EKF pose |
| **Coordination** | A finite-state machine orchestrates the full pick-and-place mission and multiplexes velocity commands between the nav, QR, and alignment controllers |
| **Operator UI** | A web dashboard (rosbridge + live video) for monitoring and manual override, reachable over the robot's own hotspot |

---

## 🧭 How it works — the mission

```
  ┌──────────┐    ┌──────────────┐    ┌──────────────┐    ┌───────────────┐
  │  NAV GET │ →  │  ALIGN GET   │ →  │   NAV LOGO   │ →  │  ALIGN LOGO   │
  │ Rack/Dock│    │ QR → company │    │ drive to bay │    │ logo align +  │
  │          │    │ + fork pickup│    │  (by company)│    │ fork drop-off │
  └──────────┘    └──────────────┘    └──────────────┘    └───────────────┘
```

1. **Navigate to source** — the forklift drives to the rack or dock and approaches the pallet.
2. **Identify & pick up** — it decodes the pallet's QR code to learn the destination company (e.g. *Emezon*, *Walmar*, *Popsi*), aligns, and lifts the pallet.
3. **Navigate to destination** — it plans a path to that company's loading bay.
4. **Align & drop off** — it detects the bay-door logo with YOLOv8, aligns precisely, and sets the pallet down.

A finite-state machine (`botoni_master`) drives this sequence and can pause, resume, or jump between steps from the dashboard or by voice command.

---

## 🏗️ System architecture

```mermaid
flowchart TD
    subgraph SENS[" Sensors "]
        CAM[Camera C920<br/>compressed JPEG]
        LID[2D LiDAR]
        ENC[Wheel encoders]
    end

    subgraph PERC[" Perception "]
        ARU[aruco_detector<br/>solvePnP · IPPE]
        QRD[qr_detector<br/>WeChat + IPPE]
        LOG[logo_detection<br/>YOLOv8]
    end

    subgraph EST[" State estimation "]
        EKF[poseKalman<br/>EKF · range–bearing<br/>χ² gating]
    end

    subgraph BRAIN[" Coordination "]
        FSM[botoni_master<br/>finite-state machine]
    end

    subgraph CTRL[" Planning &amp; control "]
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
    NAV & QRA & DOR -->|/cmd_vel · muxed| BASE[Robot base]
    FSM -.->|rosbridge| UI[Web dashboard<br/>+ live video]
```

The EKF **is** the robot's odometry source: it publishes `/odom`, while logos and QR codes (whose positions are unknown) are projected into the world with the current estimate and used for bay-door mapping — they never corrupt the filter.

---

## 📦 Packages

| Package | Role | Key modules |
|---------|------|-------------|
| **`botoni_main`** | Mission FSM — the brain | `botoni_fsm_node.py` |
| **`puzzlebot_ros`** | Localization, perception & alignment | `poseKalman.py` (EKF), `aruco_detector.py`, `qr_detector.py`, `qr_alignment_node.py`, `door_align.py` |
| **`nav_pkg`** | Global + local navigation | `nav_node_pb.py`, `astar.py`, `dwa.py` |
| **`logo_detection`** | YOLOv8 bay-door logo detection | `logo_detection.py` |
| **`slam_pkg`** | Gazebo simulation (digital twin) & mapping | `sim_nav.launch.py`, `tools/generate_arena.py`, `occupancy_grid.py` (log-odds), `MCL.py` (particle filter), `map_io.py` |
| **`voice_commands`** | HMM/MFCC voice control | `voice_node.py` |
| **`botoni_ui`** | Web dashboard | `web_server.py`, `ngrok_node.py` |

---

## 🛠️ Tech stack

- **Framework:** ROS 2 Humble · Python 3.10
- **Computer vision:** OpenCV (ArUco, `solvePnP` IPPE, WeChat QR), Ultralytics YOLOv8
- **Estimation & planning:** Extended Kalman Filter, A\*, Dynamic Window Approach, Monte-Carlo Localization (sim)
- **Compute:** NVIDIA Jetson (sensor drivers) + laptop (perception & navigation), FastDDS over UDP
- **UI:** rosbridge · web_video_server

---

## 🚀 Getting started

> Tested on Ubuntu 22.04 + ROS 2 Humble.

```bash
# 1. Clone into a ROS 2 workspace
mkdir -p ~/ros2_ws && cd ~/ros2_ws
git clone https://github.com/MDLTE/Autonomous-Warehouse-Forklift.git .

# 2. Python dependencies
pip install ultralytics opencv-python numpy scipy

# 3. ROS dependencies
sudo apt install ros-humble-rosbridge-suite ros-humble-web-video-server

# 4. Build
colcon build --symlink-install
source install/setup.bash

# 5. Launch the full stack (real robot)
ros2 launch botoni_main botoni_main.launch.py
```

The launch script prints the dashboard URL (`http://<robot-ip>:5173`) on startup.

<details>
<summary><b>Run individual nodes</b></summary>

```bash
ros2 run puzzlebot_ros poseKalman        # EKF localization
ros2 run puzzlebot_ros aruco_detector    # ArUco perception
ros2 run puzzlebot_ros qr_detector       # QR perception
ros2 run logo_detection logo_detection   # YOLOv8 bay-door logos
ros2 run nav_pkg nav_node_puzzlebot      # A* + DWA navigation
```
</details>

---

<a id="simulation"></a>

## 🖥️ Simulation (Gazebo)

The full navigation and localization stack runs in **Gazebo Classic** on a **digital twin of the real arena**: walls, shelves, conveyors and loading bays are generated from the arena's CAD dimensions, which share a coordinate frame with the real robot's ArUco landmarks (they agree to within 1.5 cm). The simulated world, the map shown by the navigation node and the EKF landmark map all come from the same script, and A* plans on the same corridors as the real robot.

![Tour mission in Gazebo: 3D view, onboard camera detecting ArUco, EKF map and live position error](docs/media/sim_tour.gif)

<sub>Five-goal tour in Gazebo (4× speed): 3D view, onboard camera with ArUco detections, EKF track (blue) vs odometry (orange) and the live EKF position error.</sub>

![Arena generated from the CAD dimensions, with the ArUco landmarks](docs/media/arena_map.png)

```bash
sudo apt install ros-humble-gazebo-ros-pkgs
colcon build --symlink-install && source install/setup.bash

ros2 launch slam_pkg sim_nav.launch.py                    # full mission tour
ros2 launch slam_pkg sim_nav.launch.py route:=docks       # visit the three loading bays
ros2 launch slam_pkg sim_nav.launch.py obstacles:=true    # add cylinders to exercise DWA
ros2 launch slam_pkg sim_nav.launch.py mission:=false     # click goals on the map window
# a fixed overhead camera covers the whole arena on /top_view/image_raw
```

What runs: `aruco_detector_sim` (ArUco + `solvePnP`) → `poseKalmanSim` (EKF, publishes `/odom_ekf`) → `nav_node_sim` (A* + DWA on live LiDAR) ← `mission_manager` (goal sequence). Simulated odometry noise (`odom_noise:=true`, on by default) makes dead-reckoning drift. While the ArUco landmarks give a reliable pose, the odometry is re-anchored to the EKF, so when they go out of view it only accumulates error from the last good fix: orange = odometry, blue = EKF.

Headless check of the same nodes (no ROS, no Gazebo), tour mission with simulated odometry error: EKF error averages ~1.4 cm, while odometry that is never corrected drifts over 1 m. In Gazebo the same tour averages ~2.6 cm.

![EKF vs odometry](docs/media/ekf_vs_odometry.png)

Reproduce it with `python3 tools/headless_sim/run_sim.py` (see [tools/headless_sim](tools/headless_sim/README.md)).

To regenerate the arena after editing the map or the marker list: `python3 src/slam_pkg/tools/generate_arena.py --preview`.

> The full pick-and-place mission in simulation (`warehouse_demo.launch.py`, QR pallets and bay doors) is **experimental** and not yet validated end to end.

---

## 🔩 Hardware

- **Drive:** differential-drive base with front-mounted forks (drives forward; camera and forks lead)
- **Forks:** lift mechanism controlled by an FPGA, commanded from ROS 2
- **Onboard:** NVIDIA Jetson — sensor drivers + Wi-Fi hotspot
- **Compute:** laptop (RTX-class GPU) for perception and navigation
- **Camera:** Logitech C920, 1280×720, calibrated (intrinsics + distortion)
- **Sensing:** 2D LiDAR · wheel encoders
- **Markers:** `DICT_4X4_50` ArUco map (96 mm) · printed QR codes (9 cm / 4.5 cm)

---

## 🎥 Demo gallery

### Real robot

| Pallet transport and drop-off (test arena) | Bay recognition with YOLOv8 (robot camera) |
|:---:|:---:|
| ![The robot carries a pallet to the shelf and drops it off](docs/media/pallet_dropoff.gif) | ![YOLOv8 detecting the delivery bays](docs/media/perception_yolo.gif) |
| The robot carries the QR-tagged pallet to the shelf, lowers it to the floor and backs away. | The onboard camera classifies each bay (white / yellow / red truck) at 84–95 % confidence while an ArUco landmark is in view. |

### Operator dashboard

![Web dashboard: camera, live map, FSM state and mission / fork controls](docs/media/dashboard.png)

<sub>Web dashboard over rosbridge: robot camera, live map (A\* path / EKF), mission state machine, destination and area buttons, and fork height presets. Shown idle, with no robot connected.</sub>

### Simulation — obstacle avoidance

![Tour with obstacles in Gazebo: the robot detours around cylinders with DWA on live LiDAR](docs/media/sim_obstacles.gif)

<sub>Same tour with three cylinders blocking the corridors (4× speed): DWA steers around them on live LiDAR and the robot still reaches all five goals.</sub>

| Tour — top view | Tour with obstacles — top view |
|:---:|:---:|
| ![A* path and driven path, free corridors](docs/media/sim_tour_nav.gif) | ![A* path and driven path with obstacle detours](docs/media/sim_obstacles_nav.gif) |
| Green: A\* path to the current goal · blue: path actually driven. | The driven path bends around each obstacle and rejoins the A\* route. |

More on the arena and the EKF-vs-odometry result in the [Simulation](#simulation) section.

---

## 👤 Author

**Marcelo De La Torre Esquinca** — Robotics & Digital Systems Engineer
[LinkedIn](https://linkedin.com/in/marcelodltorre) · [GitHub](https://github.com/MDLTE)

<sub>Simulation tooling, tests and documentation were developed with help from Claude (Anthropic).</sub>

---

<div align="center">
<sub>Licensed under the MIT License — see <a href="LICENSE">LICENSE</a>.</sub>
</div>
