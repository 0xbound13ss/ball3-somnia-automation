# window_finder.py
import pyautogui
import time

print("Move mouse to TOP-LEFT corner of game window...")
time.sleep(3)
x1, y1 = pyautogui.position()
print(f"Top-left: ({x1}, {y1})")

print("\nMove mouse to BOTTOM-RIGHT corner of game window...")
time.sleep(3)
x2, y2 = pyautogui.position()
print(f"Bottom-right: ({x2}, {y2})")

print(f"\nUse this: game_window_bounds=({x1}, {y1}, {x2-x1}, {y2-y1})")
