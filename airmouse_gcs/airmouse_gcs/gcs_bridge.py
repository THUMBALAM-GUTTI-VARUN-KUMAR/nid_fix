
import json
import time

import requests
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, String
from nav_msgs.msg import Odometry


class GCSBridge(Node):

    def __init__(self):
        super().__init__('gcs_bridge')

        self.declare_parameter(
            'backend_url',
            'http://127.0.0.1:8000/telemetry'
        )
        self.declare_parameter('publish_interval_sec', 1.0)
        self.declare_parameter('data_timeout_sec', 3.0)

        self.backend_url = self.get_parameter(
            'backend_url'
        ).value

        self.interval = float(
            self.get_parameter('publish_interval_sec').value
        )
        self.timeout = float(
            self.get_parameter('data_timeout_sec').value
        )

        self.px4_state = None
        self.altitude = None
        self.speed = None

        self.px4_time = 0.0
        self.altitude_time = 0.0
        self.odom_time = 0.0

        self.create_subscription(
            String,
            '/airmouse/px4_state',
            self.px4_callback,
            10
        )

        self.create_subscription(
            Float32,
            '/airmouse/altitude_est',
            self.altitude_callback,
            10
        )

        self.create_subscription(
            Odometry,
            '/odom',
            self.odom_callback,
            10
        )

        self.timer = self.create_timer(
            self.interval,
            self.send_telemetry
        )

        self.get_logger().info(
            f'GCS telemetry bridge started: {self.backend_url}'
        )

    def px4_callback(self, msg):
        try:
            self.px4_state = json.loads(msg.data)
            self.px4_time = time.monotonic()
        except json.JSONDecodeError:
            self.get_logger().warning('Invalid PX4 JSON received')

    def altitude_callback(self, msg):
        self.altitude = float(msg.data)
        self.altitude_time = time.monotonic()

    def odom_callback(self, msg):
        velocity = msg.twist.twist.linear

        self.speed = (
            velocity.x ** 2 +
            velocity.y ** 2 +
            velocity.z ** 2
        ) ** 0.5

        self.odom_time = time.monotonic()

    def send_telemetry(self):
        now = time.monotonic()

        if self.px4_state is None:
            return

        if not self.px4_state.get('connected', False):
            return

        if self.px4_state.get('battery_pct', -1) < 0:
            return

        if self.altitude is None or self.speed is None:
            return

        if now - self.px4_time > self.timeout:
            return

        if now - self.altitude_time > self.timeout:
            return

        if now - self.odom_time > self.timeout:
            return

        payload = {
            'altitude': self.altitude,
            'speed': self.speed,
            'battery': self.px4_state['battery_pct']
        }

        try:
            response = requests.post(
                self.backend_url,
                json=payload,
                timeout=2.0
            )
            response.raise_for_status()

            self.get_logger().info(
                'Real telemetry sent to GCS backend',
                throttle_duration_sec=5.0
            )

        except requests.RequestException as error:
            self.get_logger().warning(
                f'Backend connection failed: {error}',
                throttle_duration_sec=5.0
            )


def main(args=None):
    rclpy.init(args=args)
    node = GCSBridge()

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
