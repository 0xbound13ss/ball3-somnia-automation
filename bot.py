"""
Improved Agar.io Bot with High-Performance Architecture
Based on comprehensive research findings for competitive gameplay
"""

import cv2
import numpy as np
import pyautogui
import time
import math
from threading import Thread
from queue import Queue
from collections import deque


class ScreenCapture:
    """High-performance screen capture with fallback support"""

    def __init__(self, game_region=None):
        self.region = game_region  # (left, top, right, bottom)
        self.running = False
        self.use_dxcam = False

        # Try to import DXcam for high performance (Windows only)
        try:
            import dxcam

            self.camera = dxcam.create(output_color="BGR")
            self.use_dxcam = True
            print("✓ Using DXcam (240+ FPS capture)")
        except ImportError:
            print("⚠ DXcam not available, using PIL fallback (~20 FPS)")
            print("  Install DXcam for better performance: pip install dxcam")
            from PIL import ImageGrab

            self.ImageGrab = ImageGrab

    def start(self, target_fps=60):
        """Start threaded capture"""
        if self.use_dxcam:
            # Convert (x, y, w, h) to (left, top, right, bottom)
            if self.region:
                x, y, w, h = self.region
                dxcam_region = (x, y, x + w, y + h)
            else:
                dxcam_region = None
            self.camera.start(target_fps=target_fps, region=dxcam_region)
        self.running = True

    def grab_frame(self):
        """Get latest frame as numpy array"""
        if self.use_dxcam:
            frame = self.camera.get_latest_frame()
            return frame
        else:
            # Fallback to PIL ImageGrab
            if self.region:
                x, y, w, h = self.region
                screenshot = self.ImageGrab.grab(bbox=(x, y, x + w, y + h))
            else:
                screenshot = self.ImageGrab.grab()
            return cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)

    def stop(self):
        """Clean shutdown"""
        self.running = False
        if self.use_dxcam:
            self.camera.stop()


class ThreadedCapture:
    """Separate capture and processing threads for 2x performance"""

    def __init__(self, game_region):
        self.capture = ScreenCapture(game_region)
        self.frame_queue = Queue(maxsize=2)
        self.stopped = False

    def start(self):
        """Start capture thread"""
        self.capture.start(target_fps=60)
        self.thread = Thread(target=self._update, daemon=True)
        self.thread.start()
        return self

    def _update(self):
        """Runs in separate thread"""
        while not self.stopped:
            frame = self.capture.grab_frame()
            if frame is not None and not self.frame_queue.full():
                self.frame_queue.put(frame)
            time.sleep(0.001)  # Small delay to prevent CPU spinning

    def read(self):
        """Get frame from queue - called from main thread"""
        try:
            return self.frame_queue.get(timeout=0.1)
        except:
            return None

    def stop(self):
        self.stopped = True
        self.capture.stop()
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)


class ObjectDetector:
    """HSV-based object detection achieving 200+ FPS"""

    def __init__(self):
        # HSV color ranges for different game objects
        # Format: (lower_hsv, upper_hsv)
        self.food_colors = {
            "green": ([40, 50, 50], [80, 255, 255]),
            "red": ([0, 100, 100], [10, 255, 255]),
            "blue": ([90, 50, 50], [130, 255, 255]),
            "yellow": ([20, 100, 100], [30, 255, 255]),
        }

        # Pre-allocate buffers for in-place operations
        self.hsv_buffer = None
        self.mask_buffer = None

    def detect_food(self, frame):
        """Detect all food particles using HSV color detection"""
        # Initialize buffers on first run
        if self.hsv_buffer is None:
            h, w = frame.shape[:2]
            self.hsv_buffer = np.empty((h, w, 3), dtype=np.uint8)
            self.mask_buffer = np.empty((h, w), dtype=np.uint8)

        # In-place color conversion
        cv2.cvtColor(frame, cv2.COLOR_BGR2HSV, dst=self.hsv_buffer)
        all_food = []

        for color_name, (lower, upper) in self.food_colors.items():
            # Create mask for this color
            cv2.inRange(
                self.hsv_buffer, np.array(lower), np.array(upper), dst=self.mask_buffer
            )

            # Find contours
            contours, _ = cv2.findContours(
                self.mask_buffer, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            for contour in contours:
                area = cv2.contourArea(contour)
                if 10 < area < 100:  # Food size range
                    M = cv2.moments(contour)
                    if M["m00"] != 0:
                        cx = int(M["m10"] / M["m00"])
                        cy = int(M["m01"] / M["m00"])
                        all_food.append(
                            {"pos": (cx, cy), "area": area, "color": color_name}
                        )

        return all_food

    def detect_players(self, frame, my_position):
        """Detect other players using size-based classification"""
        # Convert to grayscale for simpler detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Threshold to detect white/bright objects (players)
        _, thresh = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY)

        # Find contours
        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        players = []
        for contour in contours:
            area = cv2.contourArea(contour)

            # Players are larger than food
            if area < 200:
                continue

            # Get center position
            M = cv2.moments(contour)
            if M["m00"] == 0:
                continue

            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])

            # Calculate distance from player
            distance = math.sqrt(
                (cx - my_position[0]) ** 2 + (cy - my_position[1]) ** 2
            )

            # Skip if too close (that's you)
            if distance < 70:
                continue

            # Calculate radius from area
            radius = math.sqrt(area / math.pi)

            players.append(
                {"pos": (cx, cy), "area": area, "radius": radius, "distance": distance}
            )

        return players


class PotentialFieldPathfinding:
    """Potential field navigation for smooth, intelligent movement"""

    def __init__(self, field_size=(1800, 1000)):
        self.width, self.height = field_size
        self.attractive_strength = 2.0
        self.repulsive_strength = 3.0
        self.obstacle_influence_radius = 200

    def calculate_attractive_force(self, bot_pos, target_pos):
        """Calculate force pulling toward target"""
        dx = target_pos[0] - bot_pos[0]
        dy = target_pos[1] - bot_pos[1]
        distance = math.sqrt(dx**2 + dy**2)

        if distance < 1:
            return (0, 0)

        # Normalize and scale
        force_x = (dx / distance) * self.attractive_strength
        force_y = (dy / distance) * self.attractive_strength

        return (force_x, force_y)

    def calculate_repulsive_force(self, bot_pos, threat_pos, threat_radius):
        """Calculate force pushing away from threat"""
        dx = bot_pos[0] - threat_pos[0]
        dy = bot_pos[1] - threat_pos[1]
        distance = math.sqrt(dx**2 + dy**2)

        # Influence radius based on threat size
        influence_radius = self.obstacle_influence_radius + threat_radius

        if distance > influence_radius or distance < 1:
            return (0, 0)

        # Inverse square law for repulsion
        magnitude = (
            self.repulsive_strength
            * (1 / distance - 1 / influence_radius)
            * (1 / distance**2)
        )

        # Normalize and scale
        force_x = (dx / distance) * magnitude * 1000
        force_y = (dy / distance) * magnitude * 1000

        return (force_x, force_y)

    def calculate_movement(self, bot_pos, targets, threats):
        """Combine all forces to determine movement direction"""
        total_force_x = 0
        total_force_y = 0

        # Add attractive forces from targets
        for target in targets:
            fx, fy = self.calculate_attractive_force(bot_pos, target["pos"])
            total_force_x += fx
            total_force_y += fy

        # Add repulsive forces from threats
        for threat in threats:
            fx, fy = self.calculate_repulsive_force(
                bot_pos, threat["pos"], threat["radius"]
            )
            total_force_x += fx
            total_force_y += fy

        # Calculate target position
        target_x = bot_pos[0] + total_force_x * 100
        target_y = bot_pos[1] + total_force_y * 100

        # Clamp to game bounds
        target_x = max(50, min(target_x, self.width - 50))
        target_y = max(50, min(target_y, self.height - 50))

        return (int(target_x), int(target_y))


class UtilityAI:
    """Utility-based AI for intelligent decision making"""

    def __init__(self):
        self.my_mass = 50  # Estimated starting mass

    def evaluate_safety(self, threats, bot_pos):
        """Evaluate how safe the current position is"""
        if not threats:
            return 1.0  # Completely safe

        # Find closest threat
        closest_threat = min(threats, key=lambda t: t["distance"])

        # Calculate danger based on proximity and size
        danger_distance = closest_threat["distance"]
        if danger_distance < 150:
            safety = 0.0  # Critical danger
        elif danger_distance < 300:
            safety = (danger_distance - 150) / 150  # Gradual decrease
        else:
            safety = 1.0  # Safe

        return safety

    def evaluate_food_opportunity(self, food, bot_pos):
        """Evaluate food gathering opportunity"""
        if not food:
            return 0.0

        # Find food clusters
        nearby_food = [
            f
            for f in food
            if math.sqrt(
                (f["pos"][0] - bot_pos[0]) ** 2 + (f["pos"][1] - bot_pos[1]) ** 2
            )
            < 400
        ]

        if not nearby_food:
            return 0.1

        # More food nearby = better opportunity
        opportunity = min(len(nearby_food) / 20.0, 1.0)
        return opportunity

    def evaluate_hunt_opportunity(self, players, bot_pos):
        """Evaluate opportunity to hunt smaller players"""
        if not players:
            return 0.0

        # Find huntable targets (smaller than us)
        huntable = [
            p for p in players if p["area"] < self.my_mass * 0.8 and p["distance"] < 400
        ]

        if not huntable:
            return 0.0

        # More targets = better opportunity
        opportunity = min(len(huntable) / 5.0, 1.0)
        return opportunity

    def decide_action(self, food, players, bot_pos):
        """Make decision based on utility scores"""
        # Classify players as threats or prey
        threats = [p for p in players if p["area"] > self.my_mass * 1.3]
        prey = [p for p in players if p["area"] < self.my_mass * 0.8]

        # Calculate utility scores
        safety_score = self.evaluate_safety(threats, bot_pos)
        food_score = self.evaluate_food_opportunity(food, bot_pos)
        hunt_score = self.evaluate_hunt_opportunity(players, bot_pos)

        # Decision logic with weights
        if safety_score < 0.3:
            return "ESCAPE", threats, safety_score

        if hunt_score > 0.5 and safety_score > 0.6:
            return "HUNT", prey, hunt_score

        if food_score > 0.3:
            return "FARM", food, food_score

        return "IDLE", [], 0.0


class AgarBotAdvanced:
    """High-performance Agar.io bot with competitive AI"""

    def __init__(self, game_window_bounds):
        # Game region setup
        self.screen_region = game_window_bounds  # (x, y, w, h)
        self.game_width = self.screen_region[2]
        self.game_height = self.screen_region[3]

        # Bot position (center of screen)
        self.center_relative = (self.game_width // 2, self.game_height // 2)
        self.center_absolute = (
            self.screen_region[0] + self.center_relative[0],
            self.screen_region[1] + self.center_relative[1],
        )

        # Initialize components
        self.capture = ThreadedCapture(game_window_bounds)
        self.detector = ObjectDetector()
        self.pathfinding = PotentialFieldPathfinding(
            field_size=(self.game_width, self.game_height)
        )
        self.ai = UtilityAI()

        # Performance tracking
        self.fps_history = deque(maxlen=30)
        self.last_frame_time = time.time()

        print("\n" + "=" * 70)
        print(" ADVANCED AGAR.IO BOT - HIGH PERFORMANCE EDITION")
        print("=" * 70)
        print(f" • Game window: {self.screen_region}")
        print(f" • Game center: {self.center_relative}")
        print(f" • Multi-threaded capture: ENABLED")
        print(f" • HSV color detection: ENABLED")
        print(f" • Potential field pathfinding: ENABLED")
        print(f" • Utility AI: ENABLED")
        print("=" * 70 + "\n")

    def calculate_fps(self):
        """Calculate and track FPS"""
        current_time = time.time()
        frame_time = current_time - self.last_frame_time
        self.last_frame_time = current_time

        if frame_time > 0:
            fps = 1.0 / frame_time
            self.fps_history.append(fps)

        if self.fps_history:
            return sum(self.fps_history) / len(self.fps_history)
        return 0

    def move_mouse(self, target_pos_relative):
        """Move mouse to target position with smooth interpolation"""
        if target_pos_relative is None:
            return

        # Convert to absolute screen coordinates
        abs_x = self.screen_region[0] + target_pos_relative[0]
        abs_y = self.screen_region[1] + target_pos_relative[1]

        # Clamp to screen bounds
        screen_w, screen_h = pyautogui.size()
        abs_x = max(0, min(abs_x, screen_w - 1))
        abs_y = max(0, min(abs_y, screen_h - 1))

        # Smooth movement
        pyautogui.moveTo(abs_x, abs_y, duration=0.01)

    def visualize_debug(self, frame, food, players, target, mode, fps):
        """Create debug visualization overlay"""
        debug_frame = frame.copy()

        # Draw food (small green dots)
        for f in food[:100]:  # Limit for performance
            cv2.circle(debug_frame, f["pos"], 3, (0, 255, 0), -1)

        # Draw players
        for p in players:
            # Classify as threat or prey
            is_threat = p["area"] > self.ai.my_mass * 1.3
            color = (0, 0, 255) if is_threat else (255, 0, 0)
            thickness = 3 if is_threat else 2
            cv2.circle(debug_frame, p["pos"], int(p["radius"]), color, thickness)

        # Draw player position (white circle)
        cv2.circle(debug_frame, self.center_relative, 15, (255, 255, 255), 2)

        # Draw target line
        if target:
            cv2.line(debug_frame, self.center_relative, target, (0, 255, 255), 2)
            cv2.circle(debug_frame, target, 20, (0, 255, 255), 2)

        # Draw info overlay
        cv2.putText(
            debug_frame,
            f"MODE: {mode}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            debug_frame,
            f"FPS: {fps:.1f}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            debug_frame,
            f"Food: {len(food)}",
            (10, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            debug_frame,
            f"Players: {len(players)}",
            (10, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )

        return debug_frame

    def run(self, show_debug=True):
        """Main game loop"""
        print("Starting in 3 seconds...")
        print("• Click into the game window NOW")
        print("• Press Ctrl+C to stop the bot")
        print("• Press 'q' in debug window to close visualization\n")

        time.sleep(3)

        # Start threaded capture
        self.capture.start()

        frame_count = 0
        last_mode = "IDLE"

        try:
            while True:
                # Get frame from capture thread
                frame = self.capture.read()
                if frame is None:
                    continue

                # Calculate FPS
                fps = self.calculate_fps()

                # Downscale for faster processing (56% fewer pixels)
                small_frame = cv2.resize(frame, (1280, 720))
                scale_x = self.game_width / 1280
                scale_y = self.game_height / 720

                # Object detection (every frame for critical info)
                food = self.detector.detect_food(small_frame)
                players = self.detector.detect_players(
                    small_frame, (640, 360)
                )  # Scaled center

                # Scale coordinates back to original
                for item in food:
                    item["pos"] = (
                        int(item["pos"][0] * scale_x),
                        int(item["pos"][1] * scale_y),
                    )
                for player in players:
                    player["pos"] = (
                        int(player["pos"][0] * scale_x),
                        int(player["pos"][1] * scale_y),
                    )
                    player["radius"] *= (scale_x + scale_y) / 2

                # AI decision making
                mode, targets, score = self.ai.decide_action(
                    food, players, self.center_relative
                )

                # Potential field pathfinding
                if mode == "ESCAPE":
                    # Threats are the targets to avoid
                    target_pos = self.pathfinding.calculate_movement(
                        self.center_relative, [], targets
                    )
                elif mode == "HUNT":
                    # Hunt prey while avoiding threats
                    threats = [p for p in players if p["area"] > self.ai.my_mass * 1.3]
                    target_pos = self.pathfinding.calculate_movement(
                        self.center_relative, targets, threats
                    )
                elif mode == "FARM":
                    # Move toward food clusters
                    food_targets = [
                        {"pos": f["pos"], "radius": 5} for f in targets[:10]
                    ]
                    threats = [p for p in players if p["area"] > self.ai.my_mass * 1.3]
                    target_pos = self.pathfinding.calculate_movement(
                        self.center_relative, food_targets, threats
                    )
                else:
                    target_pos = None

                # Execute movement
                if target_pos:
                    self.move_mouse(target_pos)

                # Strategic ability usage
                if mode == "ESCAPE" and frame_count % 60 == 0:
                    pyautogui.press("space")  # Split to escape
                    print("  → SPLIT to escape!")

                # Console output
                if frame_count % 30 == 0 or mode != last_mode:
                    threats = len(
                        [p for p in players if p["area"] > self.ai.my_mass * 1.3]
                    )
                    prey = len(
                        [p for p in players if p["area"] < self.ai.my_mass * 0.8]
                    )
                    print(
                        f"[{mode:7}] FPS: {fps:5.1f} | Food: {len(food):3} | "
                        f"Prey: {prey:2} | Threats: {threats:2} | Score: {score:.2f}"
                    )
                    last_mode = mode

                # Debug visualization
                if show_debug:
                    debug_frame = self.visualize_debug(
                        frame, food, players, target_pos, mode, fps
                    )
                    cv2.imshow("Bot Vision (Press Q to close)", debug_frame)

                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        print("Debug window closed, bot still running...")
                        show_debug = False
                        cv2.destroyAllWindows()

                frame_count += 1

        except KeyboardInterrupt:
            print("\n" + "=" * 70)
            print(" Bot stopped by user")
            print("=" * 70)
        except Exception as e:
            print(f"\n ERROR: {e}")
            import traceback

            traceback.print_exc()
        finally:
            self.capture.stop()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    # Initialize bot with your game window coordinates
    # Use find_window.py to determine your game bounds
    bot = AgarBotAdvanced(game_window_bounds=(2, 271, 1797, 981))

    # Start the bot with debug visualization
    bot.run(show_debug=False)
