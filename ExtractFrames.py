import os
import cv2
import numpy as np
from tqdm import tqdm

# ===================== CONFIG =====================
VIDEO_ROOT = "Dataset\\Videos\\Celeb-DF\\train"        # root containing original/Deepfakes
OUTPUT_ROOT = "Dataset\\Videos\\CelebDF_Pic\\train"       # where extracted frames will be saved
CLASSES = ["original", "Deepfakes"]
MAX_FRAMES = 8
IMG_SIZE = (224, 224)
# ==================================================


def extract_frames(video_path, save_dir, max_frames=8):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames == 0:
        cap.release()
        return

    indices = np.linspace(0, total_frames - 1, max_frames).astype(int) #for equally spaced frames from the video
    frames = []

    current = 0
    idx_ptr = 0

    #opening the video, checking it frame by frame and storing only the frames which is needed.
    while cap.isOpened() and idx_ptr < len(indices):
        ret, frame = cap.read()
        if not ret:
            break

        if current == indices[idx_ptr]:
            frame = cv2.resize(frame, IMG_SIZE)
            frames.append(frame)
            idx_ptr += 1

        current += 1

    cap.release()

    if len(frames) < max_frames:
        return
    #saving the frames in a folder
    os.makedirs(save_dir, exist_ok=True)
    for i, frame in enumerate(frames):
        cv2.imwrite(os.path.join(save_dir, f"{i}.jpg"), frame)


def main():
    for cls in CLASSES:
        input_dir = os.path.join(VIDEO_ROOT, cls)
        output_dir = os.path.join(OUTPUT_ROOT, cls)

        os.makedirs(output_dir, exist_ok=True)

        videos = [
            v for v in os.listdir(input_dir)
            if v.endswith((".mp4", ".avi", ".mov"))
        ]

        print(f"\nProcessing {cls} videos ({len(videos)})")

        for video in tqdm(videos):
            video_path = os.path.join(input_dir, video)
            video_name = os.path.splitext(video)[0]
            save_dir = os.path.join(output_dir, video_name) #creating new directory for each video

            # Skip if already extracted
            if os.path.exists(save_dir) and len(os.listdir(save_dir)) == MAX_FRAMES:
                continue

            extract_frames(video_path, save_dir, MAX_FRAMES)


if __name__ == "__main__":
    main()
