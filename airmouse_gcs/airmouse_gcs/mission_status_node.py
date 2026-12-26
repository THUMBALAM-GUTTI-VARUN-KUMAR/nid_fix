
import json
import time

import requests
import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32, String


PROGRESS = {
    "INIT": 0.0,
    "TAKEOFF": 15.0,
    "EXPLORE": 50.0,
    "RETURN_EXIT": 85.0,
    "LAND": 95.0,
    "DONE": 100.0
}


class MissionStatusNode(Node):

    def __init__(self):
        super().__init__('mission_status_node')

        self.declare_parameter(
            'backend_url',
            'http://127.0.0.1:8000/mission'
        )

        self.backend_url = self.get_parameter(
            'backend_url'
        ).value

        self.state = None
        self.survivors = 0
        self.last_state_time = 0.0

        self.create_subscription(
            String,
            '/airmouse/mission_state',
            self.state_callback,
            10
        )

        self.create_subscription(
            Int32,
            '/airmouse/survivor_count',
            self.survivor_callback,
            10
        )

        self.create_timer(2.0, self.send_status)

        self.get_logger().info(
            f'Mission backend bridge started: {self.backend_url}'
        )

    def state_callback(self, msg):
        self.state = msg.data
        self.last_state_time = time.monotonic()

    def survivor_callback(self, msg):
        self.survivors = max(0, int(msg.data))

    def send_status(self):
        if self.state is None:
            return

        if time.monotonic() - self.last_state_time > 5.0:
            return

        payload = {
            'status': self.state,
            'progress': PROGRESS.get(self.state, 0.0),
            'survivors': self.survivors
        }

        try:
            response = requests.post(
                self.backend_url,
                json=payload,
                timeout=2.0
            )
            response.raise_for_status()

            self.get_logger().info(
                'Mission status sent to backend',
                throttle_duration_sec=5.0
            )

        except requests.RequestException as error:
            self.get_logger().warning(
                f'Mission backend connection failed: {error}',
                throttle_duration_sec=5.0
            )


def main(args=None):
    rclpy.init(args=args)
    node = MissionStatusNode()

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
