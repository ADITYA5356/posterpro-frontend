import cv2
import sys
import os

# --- CONFIGURATION ---
ROWS = 4  # Change this to whatever you want!
COLS = 3  # Change this to whatever you want!
# ---------------------

# 1. Load the image
img = cv2.imread('sample.jpg')

# 2. Safety Check
if img is None:
    print("❌ ERROR: Could not find or read 'sample.jpg'.")
    sys.exit()

# 3. Get dimensions
height, width, channels = img.shape
print(f"✅ Image loaded! Original Size: {width}x{height}")
print(f"🔪 Slicing into a {ROWS}x{COLS} grid ({ROWS * COLS} total tiles)...")

# 4. Calculate the size of each tile
tile_h = height // ROWS
tile_w = width // COLS

# Ensure the tiles directory exists (cleans up any errors)
os.makedirs('tiles', exist_ok=True)

# 5. Dynamic Slicing using a loop
count = 1
for r in range(ROWS):
    for c in range(COLS):
        # Calculate the bounding box for this specific tile
        y_start = r * tile_h
        y_end = (r + 1) * tile_h
        x_start = c * tile_w
        x_end = (c + 1) * tile_w
        
        # Slice the matrix
        tile = img[y_start:y_end, x_start:x_end]
        
        # Save it
        cv2.imwrite(f'tiles/tile_{count}.jpg', tile)
        count += 1

print(f"🎉 Success! Generated {ROWS * COLS} tiles in your 'tiles' folder.")