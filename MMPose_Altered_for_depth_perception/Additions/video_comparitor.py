import cv2
import numpy as np

videos = [
  cv2.VideoCapture("C:/Documents/AI Projects/Dissertation/Testing different models/visualisations/ZoeDepth.mp4"),
  cv2.VideoCapture("C:/Documents/AI Projects/Dissertation/Testing different models/visualisations/Depth Anything V2.mp4"),
  cv2.VideoCapture("C:/Documents/AI Projects/Dissertation/Testing different models/visualisations/Software.mp4")
]

window_name = "Video Comparison"
tile_width = 480
tile_height = 270
state = {"selected": None, "dirty": True}


def on_mouse(event, x, y, _flags, _parameter):
    if event != cv2.EVENT_LBUTTONDOWN:
        return

    if state["selected"] is not None:
        state["selected"] = None
    elif 0 <= y < tile_height and 0 <= x < tile_width * len(videos):
        state["selected"] = x // tile_width
    else:
        return

    state["dirty"] = True


cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.resizeWindow(window_name, tile_width * len(videos), tile_height)
cv2.setMouseCallback(window_name, on_mouse)

frame_number = 0
while frame_number < max(int(video.get(cv2.CAP_PROP_FRAME_COUNT)) for video in videos):
    if state["dirty"]:
        frames = []
        full_frames = []

        for video in videos:
            video.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            ret, frame = video.read()

            if ret:
                full_frames.append(frame)
                frame = cv2.resize(frame, (tile_width, tile_height))
            else:
                full_frames.append(None)
                frame = np.zeros((tile_height, tile_width, 3), dtype=np.uint8)

            frames.append(frame)

        combined = np.hstack(frames)

        cv2.putText(
            combined,
            f"Frame: {frame_number}",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        if state["selected"] is None:
            cv2.setWindowProperty(
                window_name,
                cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_NORMAL,
            )
            cv2.resizeWindow(
                window_name,
                tile_width * len(videos),
                tile_height,
            )
            cv2.imshow(window_name, combined)
        else:
            cv2.setWindowProperty(
                window_name,
                cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_FULLSCREEN,
            )
            selected_frame = full_frames[state["selected"]]
            if selected_frame is None:
                selected_frame = np.zeros(
                    (tile_height, tile_width, 3),
                    dtype=np.uint8,
                )
            cv2.imshow(window_name, selected_frame)
        state["dirty"] = False

    key = cv2.waitKey(30) & 0xFF

    if key == ord('d'):
        frame_number += 1
        state["dirty"] = True
    elif key == ord('a') and frame_number > 0:
        frame_number -= 1
        state["dirty"] = True
    elif key == ord('q'):
        break

for video in videos:
  video.release()

cv2.destroyAllWindows()