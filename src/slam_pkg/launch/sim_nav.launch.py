#!/usr/bin/env python3
"""
sim_nav.launch.py
=================
Simulacion de navegacion del montacargas (la "entrega temprana"):

  Gazebo (arena E80 generada con las medidas del CAD)
    -> /scan (LiDAR), /camera/image_raw, /odom (plugin diff drive)
    -> /top_view/image_raw (camara cenital, toda la arena)
  aruco_detector_sim  : ArUco + solvePnP          -> /aruco/detections
  poseKalmanSim       : EKF odometria + ArUco     -> /odom_ekf
  nav_node_sim        : A* (corredores) + DWA     -> /cmd_vel
  mission_manager     : manda metas en secuencia  -> /nav_goal_pose

Uso:
  ros2 launch slam_pkg sim_nav.launch.py
  ros2 launch slam_pkg sim_nav.launch.py mission:=false        # metas a mano (clic en el mapa)
  ros2 launch slam_pkg sim_nav.launch.py route:=docks loop:=true
  ros2 launch slam_pkg sim_nav.launch.py obstacles:=true       # cilindros para probar DWA
  ros2 launch slam_pkg sim_nav.launch.py use_ekf:=false        # nav con la odometria de Gazebo
  ros2 launch slam_pkg sim_nav.launch.py odom_noise:=false     # sin ruido de odometria
  ros2 launch slam_pkg sim_nav.launch.py gui:=false            # sin ventana de Gazebo
  ros2 launch slam_pkg sim_nav.launch.py top_view:=false       # sin ventana de la camara cenital

Sin dependencias de turtlebot3 (el launch viejo leia un URDF modificado que
solo existia en una compu).
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription,
                            SetEnvironmentVariable, TimerAction)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node

# todos los nodos siguen el reloj de Gazebo (/clock): si la sim va mas lenta
# que el tiempo real, timers y velocidades siguen siendo consistentes
SIM_TIME = {'use_sim_time': True}

# robot arranca en HOME, viendo hacia +x
SPAWN = {'x': '0.35', 'y': '0.35', 'z': '0.02', 'Y': '0.0'}

# cilindros sobre los corredores que recorre la mision "tour"
OBSTACLES = [(0.56, 1.50), (2.94, 2.40), (1.55, 3.96)]


def generate_launch_description():
    pkg_slam = get_package_share_directory('slam_pkg')
    pkg_gz_ros = get_package_share_directory('gazebo_ros')

    world = os.path.join(pkg_slam, 'worlds', 'e80.world')
    robot_sdf = os.path.join(pkg_slam, 'models', 'puzzlebot_cam', 'model.sdf')
    obstacle_sdf = os.path.join(pkg_slam, 'models', 'obstacle_cylinder', 'model.sdf')

    model_path = ':'.join(filter(None, [
        os.path.join(pkg_slam, 'models'),
        os.path.join(pkg_slam, 'aruco_models'),
        os.environ.get('GAZEBO_MODEL_PATH', ''),
    ]))

    gui = LaunchConfiguration('gui')
    mission = LaunchConfiguration('mission')
    route = LaunchConfiguration('route')
    loop = LaunchConfiguration('loop')
    obstacles = LaunchConfiguration('obstacles')
    use_ekf = LaunchConfiguration('use_ekf')
    odom_noise = LaunchConfiguration('odom_noise')
    views = LaunchConfiguration('views')
    top_view = LaunchConfiguration('top_view')

    odom_topic = PythonExpression(["'/odom_ekf' if '", use_ekf, "' == 'true' else '/odom'"])

    args = [
        DeclareLaunchArgument('gui', default_value='true', description='Ventana de Gazebo'),
        DeclareLaunchArgument('mission', default_value='true', description='Lanzar mission_manager'),
        DeclareLaunchArgument('route', default_value='tour', description='tour | docks'),
        DeclareLaunchArgument('loop', default_value='false', description='Repetir la ruta'),
        DeclareLaunchArgument('obstacles', default_value='false', description='Cilindros en los corredores'),
        DeclareLaunchArgument('use_ekf', default_value='true', description='Nav con /odom_ekf (true) o /odom de Gazebo'),
        DeclareLaunchArgument('odom_noise', default_value='true', description='Ruido de odometria en el EKF'),
        DeclareLaunchArgument('views', default_value='true', description='Ventanas de OpenCV/matplotlib'),
        DeclareLaunchArgument('top_view', default_value=views, description='Ventana de la camara cenital'),
    ]

    gazebo = [
        SetEnvironmentVariable('GAZEBO_MODEL_PATH', model_path),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(pkg_gz_ros, 'launch', 'gzserver.launch.py')),
            launch_arguments={'world': world, 'verbose': 'false'}.items()),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(pkg_gz_ros, 'launch', 'gzclient.launch.py')),
            condition=IfCondition(gui)),
        Node(package='gazebo_ros', executable='spawn_entity.py', output='screen',
             arguments=['-entity', 'puzzlebot', '-file', robot_sdf,
                        '-x', SPAWN['x'], '-y', SPAWN['y'], '-z', SPAWN['z'], '-Y', SPAWN['Y']]),
    ]
    for i, (x, y) in enumerate(OBSTACLES):
        gazebo.append(Node(
            package='gazebo_ros', executable='spawn_entity.py', output='log',
            condition=IfCondition(obstacles),
            arguments=['-entity', f'obstacle_{i}', '-file', obstacle_sdf,
                       '-x', str(x), '-y', str(y), '-z', '0.0']))

    # TF fijas del robot (solo para ver /scan y la camara en RViz; los nodos no las usan)
    tf = [
        Node(package='tf2_ros', executable='static_transform_publisher', output='log',
             arguments=['--x', '0', '--y', '0', '--z', '0.11',
                        '--frame-id', 'base_footprint', '--child-frame-id', 'base_scan']),
        Node(package='tf2_ros', executable='static_transform_publisher', output='log',
             arguments=['--x', '0.05', '--y', '0', '--z', '0.11',
                        '--roll', '-1.5708', '--pitch', '0', '--yaw', '-1.5708',
                        '--frame-id', 'base_footprint', '--child-frame-id', 'camera_rgb_optical_frame']),
    ]

    stack = [
        Node(package='puzzlebot_ros', executable='aruco_detector_sim', name='aruco_detector',
             output='screen', parameters=[{**SIM_TIME, 'show_view': views}]),
        Node(package='puzzlebot_ros', executable='poseKalmanSim', name='pose_kalman_sim',
             output='screen', parameters=[{**SIM_TIME, 'show_view': views, 'odom_noise': odom_noise}]),
        Node(package='nav_pkg', executable='nav_node_sim', name='nav_node_sim', output='screen',
             parameters=[{**SIM_TIME, 'odom_topic': odom_topic, 'show_plot': views,
                          'origin_col': 21, 'origin_row': 83}]),
        Node(package='puzzlebot_ros', executable='mission_manager', name='mission_manager',
             output='screen', condition=IfCondition(mission),
             parameters=[{**SIM_TIME, 'route': route, 'loop': loop, 'start_delay_s': 5.0}]),
    ]

    # la camara publica best effort (QoS de sensores)
    top = [
        Node(package='image_tools', executable='showimage', name='top_view', output='log',
             condition=IfCondition(top_view),
             remappings=[('image', '/top_view/image_raw')],
             parameters=[{**SIM_TIME, 'reliability': 'best_effort',
                          'window_name': 'Top view'}]),
    ]

    # el stack arranca cuando Gazebo ya cargo el mundo y el robot
    return LaunchDescription(args + gazebo + tf + [TimerAction(period=6.0, actions=stack + top)])
