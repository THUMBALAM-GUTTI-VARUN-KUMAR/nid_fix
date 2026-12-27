import collections
import heapq
import math
import time

import numpy as np
try:
    from scipy.ndimage import distance_transform_edt
except ImportError:
    def distance_transform_edt(mask, max_radius=20):
        zero_mask = ~np.asarray(mask, dtype=bool)
        inf = float('inf')
        dx2 = np.where(zero_mask, 0.0, inf)
        for d in range(1, max_radius + 1):
            d_sq = float(d * d)
            if d < dx2.shape[1]:
                dx2[:, d:] = np.minimum(dx2[:, d:], np.where(zero_mask[:, :-d], d_sq, inf))
                dx2[:, :-d] = np.minimum(dx2[:, :-d], np.where(zero_mask[:, d:], d_sq, inf))
        d2 = dx2.copy()
        for d in range(1, max_radius + 1):
            d_sq = float(d * d)
            if d < d2.shape[0]:
                d2[d:, :] = np.minimum(d2[d:, :], dx2[:-d, :] + d_sq)
                d2[:-d, :] = np.minimum(d2[:-d, :], dx2[d:, :] + d_sq)
        return np.sqrt(d2)

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from rclpy.time import Time

from nav_msgs.msg import OccupancyGrid, Path
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener


class AStarPlanner:
    def __init__(self, grid, wall_clearance=None):
        self.grid = grid
        self.wall_clearance = wall_clearance
        self.height, self.width = grid.shape

    def is_free(self, point):
        x, y = point
        return 0 <= x < self.width and 0 <= y < self.height and self.grid[y, x] == 0

    def neighbors(self, point):
        x, y = point
        for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]:
            nxt = (x + dx, y + dy)
            if not self.is_free(nxt):
                continue
            if dx and dy:
                if not self.is_free((x + dx, y)) or not self.is_free((x, y + dy)):
                    continue
            step = math.hypot(dx, dy)
            if self.wall_clearance is not None:
                c = float(self.wall_clearance[nxt[1], nxt[0]])
                if c < 9.0:
                    step += (9.0 - c) * 0.45
            yield nxt, step

    def plan(self, start, goal):
        if not self.is_free(start) or not self.is_free(goal):
            return []
        queue = [(math.dist(start, goal), 0.0, start)]
        costs = {start: 0.0}
        parent = {}
        while queue:
            _, cost, current = heapq.heappop(queue)
            if cost > costs[current]:
                continue
            if current == goal:
                path = [current]
                while current in parent:
                    current = parent[current]
                    path.append(current)
                return path[::-1]
            for nxt, movement_cost in self.neighbors(current):
                new_cost = cost + movement_cost
                if new_cost < costs.get(nxt, float('inf')):
                    costs[nxt] = new_cost
                    parent[nxt] = current
                    heapq.heappush(queue, (new_cost + math.dist(nxt, goal), new_cost, nxt))
        return []


class PathPlanningNode(Node):
    def __init__(self):
        super().__init__('path_planning_node')
        self.declare_parameter('inflation_radius', 0.18)
        self.declare_parameter('planning_period', 1.0)
        self.declare_parameter('occupied_threshold', 50)
        self.declare_parameter('flight_altitude', 1.25)
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('map_topic', '/map')
        self.declare_parameter('mission_topic', '/airmouse/mission_state')
        self.declare_parameter('min_goal_distance', 0.80)
        self.declare_parameter('goal_reached_radius', 0.45)
        self.declare_parameter('blacklist_radius', 1.20)
        self.declare_parameter('min_frontier_cells', 4)
        self.declare_parameter('goal_timeout', 25.0)
        self.declare_parameter('blacklist_duration', 180.0)
        self.declare_parameter('use_arena_geofence', True)
        self.declare_parameter('arena_min_x', -0.45)
        self.declare_parameter('arena_max_x', 14.45)
        self.declare_parameter('arena_min_y', 0.65)
        self.declare_parameter('arena_max_y', 15.55)
        self.declare_parameter('use_entrance_override', False)
        self.declare_parameter('entrance_trigger_y', 2.75)
        self.declare_parameter('entrance_target_x', 0.0)
        self.declare_parameter('entrance_target_y', 3.10)

        self.goal_world = None
        self.goal_best_distance = float('inf')
        self.goal_progress_time = 0.0
        self.blacklist = []
        self.visited_cells = set()
        self.entered_maze = False
        self.map_msg = None
        self.entry_position = None
        self.mission_state = 'INIT'
        self.last_wall_clearance = None

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        map_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE
        )
        self.map_sub = self.create_subscription(
            OccupancyGrid, self.get_parameter('map_topic').value, self.map_callback, map_qos
        )
        self.mission_sub = self.create_subscription(
            String, self.get_parameter('mission_topic').value, self.mission_callback, 10
        )
        self.path_pub = self.create_publisher(Path, '/planned_path', 10)
        self.waypoint_pub = self.create_publisher(PoseStamped, '/next_waypoint', 10)
        self.status_pub = self.create_publisher(String, '/planner_status', 10)
        self.timer = self.create_timer(
            self.get_parameter('planning_period').value, self.planning_callback
        )
        self.get_logger().info('NIDAR AirMouse Path Planning Node started (arena geofence active)')

    def map_callback(self, msg):
        self.map_msg = msg

    def mission_callback(self, msg):
        new_state = msg.data.strip().upper()
        if new_state == self.mission_state:
            return
        if new_state == 'INIT':
            self.entry_position = None
            self.visited_cells.clear()
            self.entered_maze = False
        self.goal_world = None
        self.blacklist.clear()
        self.mission_state = new_state

    def publish_status(self, status):
        self.status_pub.publish(String(data=status))

    def clear_path(self, status):
        msg = Path()
        if self.map_msg is not None:
            msg.header.frame_id = self.map_msg.header.frame_id
        msg.header.stamp = self.get_clock().now().to_msg()
        self.path_pub.publish(msg)
        self.publish_status(status)

    def get_drone_position(self):
        try:
            transform = self.tf_buffer.lookup_transform(
                self.map_msg.header.frame_id,
                self.get_parameter('base_frame').value,
                Time()
            )
            p = transform.transform.translation
            return p.x, p.y
        except Exception:
            return None

    def map_origin_yaw(self):
        q = self.map_msg.info.origin.orientation
        return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))

    def world_to_grid(self, wx, wy):
        info = self.map_msg.info
        yaw = self.map_origin_yaw()
        dx = wx - info.origin.position.x
        dy = wy - info.origin.position.y
        gx = math.cos(yaw) * dx + math.sin(yaw) * dy
        gy = -math.sin(yaw) * dx + math.cos(yaw) * dy
        return math.floor(gx / info.resolution), math.floor(gy / info.resolution)

    def grid_to_world(self, gx, gy):
        info = self.map_msg.info
        yaw = self.map_origin_yaw()
        x = (gx + 0.5) * info.resolution
        y = (gy + 0.5) * info.resolution
        return (
            info.origin.position.x + math.cos(yaw) * x - math.sin(yaw) * y,
            info.origin.position.y + math.sin(yaw) * x + math.cos(yaw) * y,
        )

    def _inside_maze_arena(self, wx, wy):
        if not bool(self.get_parameter('use_arena_geofence').value):
            return True
        min_x = float(self.get_parameter('arena_min_x').value)
        max_x = float(self.get_parameter('arena_max_x').value)
        min_y = float(self.get_parameter('arena_min_y').value)
        max_y = float(self.get_parameter('arena_max_y').value)
        return min_x <= wx <= max_x and min_y <= wy <= max_y

    def _apply_arena_geofence(self, safe_grid):
        if not bool(self.get_parameter('use_arena_geofence').value):
            return safe_grid
        info = self.map_msg.info
        yaw = self.map_origin_yaw()
        ys, xs = np.indices((info.height, info.width), dtype=np.float64)
        lx = (xs + 0.5) * info.resolution
        ly = (ys + 0.5) * info.resolution
        wx = info.origin.position.x + math.cos(yaw) * lx - math.sin(yaw) * ly
        wy = info.origin.position.y + math.sin(yaw) * lx + math.cos(yaw) * ly
        min_x = float(self.get_parameter('arena_min_x').value)
        max_x = float(self.get_parameter('arena_max_x').value)
        min_y = float(self.get_parameter('arena_min_y').value)
        max_y = float(self.get_parameter('arena_max_y').value)
        outside = (wx < min_x) | (wx > max_x) | (wy < min_y) | (wy > max_y)
        return np.where(outside, 100, safe_grid)

    def inflate_obstacles(self, grid):
        resolution = self.map_msg.info.resolution
        radius = float(self.get_parameter('inflation_radius').value)
        threshold = self.get_parameter('occupied_threshold').value
        occupied = grid >= threshold
        unknown = grid != 0
        # Inflate ONLY real walls by inflation_radius so 1.0m doorways around unmapped corners never pinch shut
        padded_occ = np.pad(~occupied, 1, constant_values=False)
        wall_clearance = distance_transform_edt(padded_occ)[1:-1, 1:-1]
        self.last_wall_clearance = wall_clearance
        return np.where(
            unknown | (wall_clearance * resolution <= radius + 0.5 * resolution),
            100,
            0,
        )

    def _visited_key(self, wx, wy):
        return (int(math.floor(wx / 0.75)), int(math.floor(wy / 0.75)))

    def _reachable_mask(self, safe_grid, start):
        h, w = safe_grid.shape
        mask = np.zeros((h, w), dtype=bool)
        if start is None:
            return safe_grid == 0
        sx, sy = start
        if not (0 <= sx < w and 0 <= sy < h and safe_grid[sy, sx] == 0):
            return mask
        q = collections.deque([(sx, sy)])
        mask[sy, sx] = True
        while q:
            cx, cy = q.popleft()
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < w and 0 <= ny < h and not mask[ny, nx] and safe_grid[ny, nx] == 0:
                    mask[ny, nx] = True
                    q.append((nx, ny))
        return mask

    def find_frontiers(self, raw_grid, safe_grid, start=None):
        unknown = raw_grid == -1
        adjacent = np.zeros_like(unknown)
        adjacent[1:, :] |= unknown[:-1, :]
        adjacent[:-1, :] |= unknown[1:, :]
        adjacent[:, 1:] |= unknown[:, :-1]
        adjacent[:, :-1] |= unknown[:, 1:]
        frontier = adjacent & (raw_grid == 0)
        if not np.any(frontier):
            return []

        reachable = self._reachable_mask(safe_grid, start)
        if not np.any(reachable):
            return []

        h, w = frontier.shape
        fys, fxs = np.where(frontier)
        # Keep only frontier pixels strictly inside the arena (prevents outside-portal pixels luring drone back)
        min_x = float(self.get_parameter('arena_min_x').value)
        max_x = float(self.get_parameter('arena_max_x').value)
        min_y = float(self.get_parameter('arena_min_y').value)
        max_y = float(self.get_parameter('arena_max_y').value)
        use_geo = bool(self.get_parameter('use_arena_geofence').value)
        frontier_set = set()
        for fx, fy in zip(fxs.tolist(), fys.tolist()):
            if use_geo:
                wx, wy = self.grid_to_world(fx, fy)
                if not (min_x <= wx <= max_x and (min_y + 0.15) <= wy <= max_y):
                    continue
            frontier_set.add((fx, fy))
        if not frontier_set:
            return []

        seen = set()
        min_cells = int(self.get_parameter('min_frontier_cells').value)
        resolution = self.map_msg.info.resolution
        search_r = max(5, int(math.ceil((float(self.get_parameter('inflation_radius').value) + 0.35) / resolution)))

        targets = {}
        for pt in frontier_set:
            if pt in seen:
                continue
            comp = []
            q = collections.deque([pt])
            seen.add(pt)
            while q:
                cx, cy = q.popleft()
                comp.append((cx, cy))
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        nb = (cx + dx, cy + dy)
                        if nb in frontier_set and nb not in seen:
                            seen.add(nb)
                            q.append(nb)
            if len(comp) < min_cells:
                continue

            # Sample candidate anchors evenly across the cluster and snap ONLY to guaranteed-reachable cells
            comp_sorted = sorted(comp, key=lambda p: (p[0], p[1]))
            step = max(1, len(comp_sorted) // 6)
            anchors = comp_sorted[::step]
            if comp_sorted[-1] not in anchors:
                anchors.append(comp_sorted[-1])

            for ix, iy in anchors:
                best_cell = None
                best_d2 = float('inf')
                y0, y1 = max(0, iy - search_r), min(h - 1, iy + search_r)
                x0, x1 = max(0, ix - search_r), min(w - 1, ix + search_r)
                sub_reach = reachable[y0:y1 + 1, x0:x1 + 1]
                if not np.any(sub_reach):
                    continue
                sys_idx, sxs_idx = np.where(sub_reach)
                for dy_i, dx_i in zip(sys_idx.tolist(), sxs_idx.tolist()):
                    gx, gy = x0 + dx_i, y0 + dy_i
                    d2 = (gx - ix) ** 2 + (gy - iy) ** 2
                    if d2 < best_d2:
                        wx, wy = self.grid_to_world(gx, gy)
                        if self._inside_maze_arena(wx, wy):
                            best_d2 = d2
                            best_cell = (gx, gy)
                if best_cell is not None:
                    prev = targets.get(best_cell, 0)
                    if len(comp) > prev:
                        targets[best_cell] = len(comp)

        return list(targets.items())

    def exploration_path(self, planner, start, frontiers):
        minimum = float(self.get_parameter('min_goal_distance').value)
        resolution = self.map_msg.info.resolution
        target_weights = {
            p: size for p, size in frontiers
            if p != start and math.dist(start, p) * resolution >= minimum
        }
        if not target_weights:
            return []

        # Run single-source Dijkstra to reach all candidate frontier clusters and pick best score
        queue = [(0.0, start)]
        costs = {start: 0.0}
        parent = {}
        reached = {}
        while queue and len(reached) < len(target_weights):
            cost, current = heapq.heappop(queue)
            if cost > costs[current]:
                continue
            if current in target_weights and current not in reached:
                reached[current] = cost
                if len(reached) == len(target_weights):
                    break
            for nxt, step_cost in planner.neighbors(current):
                new_cost = cost + step_cost
                if new_cost < costs.get(nxt, float('inf')):
                    costs[nxt] = new_cost
                    parent[nxt] = current
                    heapq.heappush(queue, (new_cost, nxt))

        if not reached:
            return []

        def score(cell):
            travel_m = reached[cell] * resolution
            wx, wy = self.grid_to_world(*cell)
            visited_pen = 6.0 if self._visited_key(wx, wy) in self.visited_cells else 0.0
            size_bonus = min(3.0, target_weights[cell] * 0.05)
            return travel_m + visited_pen - size_bonus

        best_goal = min(reached.keys(), key=score)
        path = [best_goal]
        cur = best_goal
        while cur in parent:
            cur = parent[cur]
            path.append(cur)
        return path[::-1]

    def retire_goal(self, now):
        if self.goal_world is not None:
            duration = self.get_parameter('blacklist_duration').value
            self.blacklist.append((self.goal_world, now + duration))
        self.goal_world = None

    def _now(self):
        return self.get_clock().now().nanoseconds / 1e9

    def select_exploration_path(self, planner, start, position, frontiers):
        now = self._now()
        self.visited_cells.add(self._visited_key(*position))
        self.blacklist = [(p, exp) for p, exp in self.blacklist if exp > now]
        reached_radius = float(self.get_parameter('goal_reached_radius').value)
        if self.goal_world is not None:
            goal = self.world_to_grid(*self.goal_world)
            distance = math.dist(position, self.goal_world)
            if distance <= reached_radius:
                self.retire_goal(now)
            else:
                if distance < self.goal_best_distance - 0.05:
                    self.goal_best_distance = distance
                    self.goal_progress_time = now
                path = planner.plan(start, goal)
                timeout = self.get_parameter('goal_timeout').value
                if len(path) > 1 and now - self.goal_progress_time < timeout:
                    return path
                self.retire_goal(now)

        bl_radius = float(self.get_parameter('blacklist_radius').value)
        candidates = [
            (p, sz) for p, sz in frontiers
            if all(math.dist(self.grid_to_world(*p), old) >= bl_radius for old, _ in self.blacklist)
        ]
        path = self.exploration_path(planner, start, candidates)
        if not path and frontiers:
            # Fallback: allow smaller blacklist radius if all major clusters were blacklisted
            candidates = [
                (p, sz) for p, sz in frontiers
                if all(math.dist(self.grid_to_world(*p), old) >= 0.45 for old, _ in self.blacklist)
            ]
            path = self.exploration_path(planner, start, candidates)
        if len(path) > 1:
            self.goal_world = self.grid_to_world(*path[-1])
            self.goal_best_distance = math.dist(position, self.goal_world)
            self.goal_progress_time = now
            self.get_logger().info(f'New exploration goal: {self.goal_world}')
        return path

    def _publish_single_waypoint(self, wx, wy, status):
        wp = PoseStamped()
        wp.header.frame_id = self.map_msg.header.frame_id
        wp.header.stamp = self.get_clock().now().to_msg()
        wp.pose.position.x = float(wx)
        wp.pose.position.y = float(wy)
        wp.pose.position.z = float(self.get_parameter('flight_altitude').value)
        wp.pose.orientation.w = 1.0
        self.waypoint_pub.publish(wp)
        self.publish_status(status)

    def publish_path(self, cells):
        path_msg = Path()
        path_msg.header.frame_id = self.map_msg.header.frame_id
        path_msg.header.stamp = self.get_clock().now().to_msg()
        altitude = self.get_parameter('flight_altitude').value
        for gx, gy in cells:
            wx, wy = self.grid_to_world(gx, gy)
            pose = PoseStamped()
            pose.header = path_msg.header
            pose.pose.position.x = wx
            pose.pose.position.y = wy
            pose.pose.position.z = altitude
            pose.pose.orientation.w = 1.0
            path_msg.poses.append(pose)
        self.path_pub.publish(path_msg)
        if len(path_msg.poses) > 1:
            # Corner-safe lookahead: max 6 cells (0.30 m), stopping before >30 deg bends so drone centers in 1.0m turns
            max_idx = min(6, len(path_msg.poses) - 1)
            chosen_idx = max_idx
            p0 = path_msg.poses[0].pose.position
            p1 = path_msg.poses[min(2, len(path_msg.poses) - 1)].pose.position
            h0 = math.atan2(p1.y - p0.y, p1.x - p0.x)
            for idx in range(3, max_idx + 1):
                pa = path_msg.poses[idx - 1].pose.position
                pb = path_msg.poses[idx].pose.position
                hi = math.atan2(pb.y - pa.y, pb.x - pa.x)
                diff = abs(math.atan2(math.sin(hi - h0), math.cos(hi - h0)))
                if diff > math.radians(30.0):
                    chosen_idx = idx - 1
                    break
            self.waypoint_pub.publish(path_msg.poses[max(1, chosen_idx)])

    def _room_waypoints(self, start, planner, raw_grid, position):
        rooms = [
            (3.70, 2.10), (7.30, 2.10), (13.30, 2.20),
            (0.60, 9.10), (8.10, 8.20), (12.90, 9.60),
            (2.00, 12.50), (7.00, 12.50), (12.00, 13.50),
        ]
        # Prefer unvisited rooms farthest from recent blacklist, nearest reachable first
        ordered = sorted(rooms, key=lambda pt: math.dist(position, pt))
        for rx, ry in ordered:
            if self._visited_key(rx, ry) in self.visited_cells:
                continue
            if any(math.dist((rx, ry), old) < 1.5 for old, _ in self.blacklist):
                continue
            if math.dist(position, (rx, ry)) < 0.75:
                continue
            goal = self._nearest_free_start(planner, raw_grid, self.world_to_grid(rx, ry))
            if goal is None:
                continue
            path = planner.plan(start, goal)
            if len(path) > 1:
                self.goal_world = self.grid_to_world(*goal)
                self.goal_best_distance = math.dist(position, self.goal_world)
                self.goal_progress_time = self._now()
                self.get_logger().info(f'New room exploration goal: {self.goal_world}')
                return path
        return []

    def _plan_return_path(self, start, raw_grid, safe_grid, target_world):
        """Plan back to target_world, routing to the closest reachable free cell if home is on an unknown edge."""
        def best_reachable(grid_arr, start_cell):
            pl = AStarPlanner(grid_arr)
            sc = self._nearest_free_start(pl, raw_grid, start_cell)
            if sc is None:
                return []
            target_cell = self.world_to_grid(*target_world)
            if pl.is_free(target_cell):
                direct = pl.plan(sc, target_cell)
                if direct:
                    return direct
            # Dijkstra over all reachable cells to find the closest one to target_world
            queue = [(0.0, sc)]
            costs = {sc: 0.0}
            parent = {}
            best_cell = sc
            best_dist = math.dist(self.grid_to_world(*sc), target_world)
            while queue:
                cost, cur = heapq.heappop(queue)
                if cost > costs[cur]:
                    continue
                d = math.dist(self.grid_to_world(*cur), target_world)
                if d < best_dist:
                    best_dist = d
                    best_cell = cur
                for nxt, step_cost in pl.neighbors(cur):
                    nc = cost + step_cost
                    if nc < costs.get(nxt, float('inf')):
                        costs[nxt] = nc
                        parent[nxt] = cur
                        heapq.heappush(queue, (nc, nxt))
            if best_cell == sc and best_dist > 0.6:
                return []
            path = [best_cell]
            cur = best_cell
            while cur in parent:
                cur = parent[cur]
                path.append(cur)
            return path[::-1]

        path = best_reachable(safe_grid, start)
        if path:
            return path

        # Fallback: relax unknown-cell blocking near home, inflating only occupied walls by 0.20 m
        resolution = self.map_msg.info.resolution
        threshold = self.get_parameter('occupied_threshold').value
        occupied = raw_grid >= threshold
        padded = np.pad(~occupied, 1, constant_values=False)
        clearance = distance_transform_edt(padded)[1:-1, 1:-1]
        relaxed_grid = np.where(occupied | (clearance * resolution <= 0.20), 100, 0)
        return best_reachable(relaxed_grid, start)

    def _nearest_free_start(self, planner, raw_grid, start):
        if planner.is_free(start):
            return start
        sx, sy = start
        threshold = self.get_parameter('occupied_threshold').value
        if not (0 <= sx < planner.width and 0 <= sy < planner.height):
            return None
        if raw_grid[sy, sx] >= threshold:
            return None
        max_cells = max(2, int(math.ceil((self.get_parameter('inflation_radius').value + 0.15) / self.map_msg.info.resolution)))
        best = None
        best_dist = float('inf')
        for dy in range(-max_cells, max_cells + 1):
            for dx in range(-max_cells, max_cells + 1):
                cand = (sx + dx, sy + dy)
                if planner.is_free(cand):
                    d = dx * dx + dy * dy
                    if d < best_dist:
                        best_dist = d
                        best = cand
        return best

    def planning_callback(self):
        if self.map_msg is None:
            self.clear_path('WAITING_FOR_MAP')
            return
        position = self.get_drone_position()
        if position is None:
            self.clear_path('WAITING_FOR_TF')
            return
        if self.entry_position is None and self.mission_state in ('INIT', 'TAKEOFF'):
            self.entry_position = position
        if self.mission_state not in ('EXPLORE', 'RETURN_EXIT'):
            self.clear_path('IDLE')
            return

        trigger_y = float(self.get_parameter('entrance_trigger_y').value)
        if position[1] >= trigger_y:
            self.entered_maze = True

        if (
            self.mission_state == 'EXPLORE'
            and bool(self.get_parameter('use_entrance_override').value)
            and not self.entered_maze
            and position[1] < trigger_y
        ):
            self._publish_single_waypoint(
                float(self.get_parameter('entrance_target_x').value),
                float(self.get_parameter('entrance_target_y').value),
                'ENTERING_MAZE',
            )
            return

        info = self.map_msg.info
        raw_grid = np.array(self.map_msg.data, dtype=np.int16).reshape((info.height, info.width))
        safe_grid = self.inflate_obstacles(raw_grid)
        if self.mission_state == 'EXPLORE' and self._inside_maze_arena(*position):
            safe_grid = self._apply_arena_geofence(safe_grid)
        planner = AStarPlanner(safe_grid, self.last_wall_clearance)
        start = self._nearest_free_start(planner, raw_grid, self.world_to_grid(*position))

        if start is None:
            self.clear_path('START_BLOCKED')
            return

        if self.mission_state == 'RETURN_EXIT':
            if self.entry_position is None:
                self.clear_path('ENTRY_NOT_SAVED')
                return
            dist_to_entry = math.dist(position, self.entry_position)
            if dist_to_entry <= 0.18:
                self.clear_path('EXIT_REACHED')
                return
            if dist_to_entry <= 0.65:
                self._publish_single_waypoint(
                    self.entry_position[0], self.entry_position[1], 'RETURNING_TO_EXIT'
                )
                return
            path = self._plan_return_path(start, raw_grid, safe_grid, self.entry_position)
            if not path:
                self.clear_path('RETURN_PATH_BLOCKED')
                return
            if len(path) == 1:
                self._publish_single_waypoint(
                    self.entry_position[0], self.entry_position[1], 'RETURNING_TO_EXIT'
                )
                return
            self.publish_path(path)
            self.publish_status('RETURNING_TO_EXIT')
        elif self.mission_state == 'EXPLORE':
            frontiers = self.find_frontiers(raw_grid, safe_grid, start)
            path = self.select_exploration_path(planner, start, position, frontiers)
            if not path:
                path = self._room_waypoints(start, planner, raw_grid, position)
            if not path:
                self.clear_path('NO_REACHABLE_FRONTIER')
                return
            self.publish_path(path)
            self.publish_status('EXPLORING')


def main(args=None):
    rclpy.init(args=args)
    node = PathPlanningNode()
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
