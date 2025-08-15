# Traffic Lane Vehicle Detection 

This project uses **YOLOv8** and **DeepSORT** to detect, track, and count vehicles in specific lanes from a traffic video.

---

## Features
- Automatically downloads the traffic video from YouTube (via `yt_dlp`) if not available locally.
- Detects **cars, bikes, buses, and trucks** using YOLOv8.
- Tracks vehicles across frames using **DeepSORT**.
- Counts vehicles per lane.
- Saves:
  - Annotated output video (`output_annotated.mp4`)
  - CSV file with detection logs (`vehicle_counts.csv`)
  - NumPy file with data (`vehicle_counts.npy`)

---

## Project Structure
