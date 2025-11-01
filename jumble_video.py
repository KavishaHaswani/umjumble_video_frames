import cv2
import numpy as np
import random

# Input and output paths
input_path = "input.mp4"
output_path = "jumbled.mp4"

# Read input video
cap = cv2.VideoCapture(input_path)
fps = cap.get(cv2.CAP_PROP_FPS)
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# Extract frames
frame_list = []
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_list.append(frame)
cap.release()

# Shuffle frame order
indices = list(range(len(frame_list)))
random.shuffle(indices)
jumbled_frames = [frame_list[i] for i in indices]

# Write out jumbled video
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
for f in jumbled_frames:
    out.write(f)
out.release()

print(f"Video jumbled and saved to {output_path}")
