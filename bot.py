import pyautogui
import cv2
import numpy as np
from PIL import ImageGrab
import time


class AgarBotSimple:
    def __init__(self, game_window_bounds):
        self.screen_region = game_window_bounds

        # Calculate center of the GAME WINDOW
        self.game_width = self.screen_region[2]
        self.game_height = self.screen_region[3]
        self.center_relative = (self.game_width // 2, self.game_height // 2)

        # Absolute screen position of center
        self.center_absolute = (
            self.screen_region[0] + self.center_relative[0],
            self.screen_region[1] + self.center_relative[1],
        )

        self.my_score_estimate = 50

        print(f"✓ Game window: {self.screen_region}")
        print(f"✓ Game center (relative): {self.center_relative}")
        print(f"✓ Game center (absolute): {self.center_absolute}")

    def capture_screen(self):
        """Capture only the game area"""
        x, y, w, h = self.screen_region
        screenshot = ImageGrab.grab(bbox=(x, y, x + w, y + h))
        return cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)

    def detect_objects(self, frame):
        """Detect food and players on the game field"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Threshold to detect white/bright objects
        _, thresh = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY)

        # Find all white blobs
        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        food = []
        players = []

        for contour in contours:
            area = cv2.contourArea(contour)

            # Skip tiny noise
            if area < 8:
                continue

            # Get center position
            M = cv2.moments(contour)
            if M["m00"] == 0:
                continue

            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])

            # Calculate distance from your position (center)
            distance = np.sqrt(
                (cx - self.center_relative[0]) ** 2
                + (cy - self.center_relative[1]) ** 2
            )

            # Skip objects too close to center (that's you)
            if distance < 70:
                continue

            # Classify by size
            if area < 200:  # Small = food
                food.append({"pos": (cx, cy), "distance": distance, "area": area})
            else:  # Large = player
                # Estimate threat based on size
                your_estimated_area = 1500 + (self.my_score_estimate * 10)
                is_threat = area > your_estimated_area * 1.3

                players.append(
                    {
                        "pos": (cx, cy),
                        "distance": distance,
                        "area": area,
                        "threat": is_threat,
                    }
                )

        return food, players

    def find_best_move(self, food, players):
        """AI decision making"""

        # PRIORITY 1: Escape from nearby threats
        nearby_threats = [p for p in players if p["threat"] and p["distance"] < 300]

        if nearby_threats:
            # Find closest threat
            closest_threat = min(nearby_threats, key=lambda p: p["distance"])

            # Calculate escape vector (move away from threat)
            dx = self.center_relative[0] - closest_threat["pos"][0]
            dy = self.center_relative[1] - closest_threat["pos"][1]

            # Extend the vector
            magnitude = np.sqrt(dx**2 + dy**2)
            if magnitude > 0:
                dx = dx / magnitude * 400
                dy = dy / magnitude * 400

            escape_x = int(self.center_relative[0] + dx)
            escape_y = int(self.center_relative[1] + dy)

            # Clamp to game bounds
            escape_x = max(50, min(escape_x, self.game_width - 50))
            escape_y = max(50, min(escape_y, self.game_height - 50))

            return "ESCAPE", (escape_x, escape_y)

        # PRIORITY 2: Hunt smaller players
        prey = [p for p in players if not p["threat"] and p["distance"] < 400]

        if prey:
            # Chase closest prey
            target = min(prey, key=lambda p: p["distance"])
            return "HUNT", target["pos"]

        # PRIORITY 3: Farm food efficiently
        if food:
            # Get food within reasonable distance
            close_food = [f for f in food if f["distance"] < 400]

            if len(close_food) >= 3:
                # Move toward center of food cluster
                avg_x = int(sum(f["pos"][0] for f in close_food) / len(close_food))
                avg_y = int(sum(f["pos"][1] for f in close_food) / len(close_food))
                return "FARM", (avg_x, avg_y)

            elif food:
                # Just go to nearest food
                nearest = min(food, key=lambda f: f["distance"])
                return "FARM", nearest["pos"]

        return "IDLE", None

    def move_mouse(self, target_pos_relative):
        """Move mouse to target position"""
        if target_pos_relative is None:
            return

        # Convert relative game coordinates to absolute screen coordinates
        abs_x = self.screen_region[0] + target_pos_relative[0]
        abs_y = self.screen_region[1] + target_pos_relative[1]

        # Clamp to screen bounds for safety
        screen_w, screen_h = pyautogui.size()
        abs_x = max(0, min(abs_x, screen_w - 1))
        abs_y = max(0, min(abs_y, screen_h - 1))

        # Move smoothly
        pyautogui.moveTo(abs_x, abs_y, duration=0.02)

    def run(self, show_debug=True):
        """Main game loop"""
        print("\n" + "=" * 70)
        print(" AGAR.IO BOT - STARTING IN 3 SECONDS")
        print("=" * 70)
        print(" • Click into the game window NOW")
        print(" • Press Ctrl+C to stop the bot")
        print(" • Close debug window with 'q' key")
        print("=" * 70 + "\n")

        time.sleep(3)

        frame_count = 0
        last_mode = "IDLE"

        try:
            while True:
                # Capture game state
                frame = self.capture_screen()

                # Detect objects
                food, players = self.detect_objects(frame)

                # Make decision
                mode, target = self.find_best_move(food, players)

                # Execute movement
                if target:
                    self.move_mouse(target)

                # Use abilities strategically
                if mode == "ESCAPE" and frame_count % 60 == 0:
                    pyautogui.press("t")  # Dash to escape
                    print("  → Using DASH (T) to escape!")

                elif mode == "HUNT" and frame_count % 100 == 0:
                    pyautogui.press("r")  # Lightning attack
                    print("  → Using LIGHTNING (R) to attack!")

                # Console output
                if frame_count % 30 == 0 or mode != last_mode:
                    threats = len([p for p in players if p["threat"]])
                    prey_count = len([p for p in players if not p["threat"]])
                    print(
                        f"[{mode:7}] Food: {len(food):3} | "
                        f"Prey: {prey_count:2} | Threats: {threats:2}"
                    )
                    last_mode = mode

                # Visual debug window
                if show_debug:
                    debug_frame = frame.copy()

                    # Draw food (green dots)
                    for f in food[:100]:  # Limit for performance
                        cv2.circle(debug_frame, f["pos"], 3, (0, 255, 0), -1)

                    # Draw players
                    for p in players:
                        if p["threat"]:
                            # Red = dangerous
                            cv2.circle(debug_frame, p["pos"], 12, (0, 0, 255), 3)
                        else:
                            # Blue = prey
                            cv2.circle(debug_frame, p["pos"], 10, (255, 0, 0), 2)

                    # Draw center (you)
                    cv2.circle(
                        debug_frame, self.center_relative, 15, (255, 255, 255), 2
                    )

                    # Draw target line
                    if target:
                        cv2.line(
                            debug_frame, self.center_relative, target, (0, 255, 255), 2
                        )
                        cv2.circle(debug_frame, target, 20, (0, 255, 255), 2)

                    # Add mode text
                    cv2.putText(
                        debug_frame,
                        f"MODE: {mode}",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (255, 255, 255),
                        2,
                    )

                    cv2.imshow("Bot Vision (Press Q to close)", debug_frame)

                    # Check for 'q' key to close debug window
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        print("Debug window closed, bot still running...")
                        show_debug = False
                        cv2.destroyAllWindows()

                frame_count += 1
                time.sleep(0.05)  # 20 FPS

        except KeyboardInterrupt:
            print("\n\n" + "=" * 70)
            print(" Bot stopped by user")
            print("=" * 70)
        except Exception as e:
            print(f"\n ERROR: {e}")
            import traceback

            traceback.print_exc()
        finally:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    # Initialize bot with your game window coordinates
    bot = AgarBotSimple(game_window_bounds=(2, 271, 1797, 981))

    # Start the bot (with visual debug window)
    bot.run(show_debug=False)
