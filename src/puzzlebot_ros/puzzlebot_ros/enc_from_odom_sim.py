#!/usr/bin/env python3
"""
enc_from_odom_sim.py — Puente odometria -> encoders falsos (simulacion).

qr_alignment_node usa odometria LOCAL por encoders (/VelocityEncR, /VelocityEncL)
para medir el avance al insertar el pallet. En sim no hay encoders, asi que
generamos esas velocidades de rueda a partir del /odom de Gazebo, usando el
MISMO radio/base que qr_alignment para que reconstruya la (v,w) real:

    qr_alignment:  v = R*(wr+wl)/2 ,  w = R*(wr-wl)/B
    inverso aqui:  wr = (v + w*B/2)/R ,  wl = (v - w*B/2)/R

Sub: /odom (Odometry de Gazebo)
Pub: /VelocityEncR, /VelocityEncL (Float32, rad/s)
"""

import rclpy
from rclpy.node import Node
from rclpy import qos
from nav_msgs.msg import Odometry
from std_msgs.msg import Float32

# mismos que qr_alignment_node
WHEEL_RADIUS = 0.0391
WHEEL_BASE   = 0.180


class EncFromOdom(Node):
    def __init__(self):
        super().__init__('enc_from_odom_sim')
        self.declare_parameter('odom_topic', '/odom')
        topic = self.get_parameter('odom_topic').value

        self.pub_r = self.create_publisher(Float32, '/VelocityEncR', qos.qos_profile_sensor_data)
        self.pub_l = self.create_publisher(Float32, '/VelocityEncL', qos.qos_profile_sensor_data)
        self.create_subscription(Odometry, topic, self._cb, qos.qos_profile_sensor_data)
        self.get_logger().info(f'enc_from_odom_sim listo (odom: {topic})')

    def _cb(self, msg: Odometry):
        v = msg.twist.twist.linear.x
        w = msg.twist.twist.angular.z
        wr = (v + w * WHEEL_BASE / 2.0) / WHEEL_RADIUS
        wl = (v - w * WHEEL_BASE / 2.0) / WHEEL_RADIUS
        self.pub_r.publish(Float32(data=float(wr)))
        self.pub_l.publish(Float32(data=float(wl)))


def main(args=None):
    rclpy.init(args=args)
    node = EncFromOdom()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
