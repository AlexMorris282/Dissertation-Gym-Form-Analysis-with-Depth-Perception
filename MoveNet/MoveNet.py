import tensorflow as tf
import numpy as np
import cv2
import argparse
from pathlib import Path

# Import matplotlib libraries
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
import matplotlib.patches as patches

import imageio



# Dictionary that maps from joint names to keypoint indices.
KEYPOINT_DICT = {
    #'nose': 0,
    #'left_eye': 1,
    #'right_eye': 2,
    #'left_ear': 3,
    #'right_ear': 4,
    'left_shoulder': 5,
    'right_shoulder': 6,
    'left_elbow': 7,
    'right_elbow': 8,
    'left_wrist': 9,
    'right_wrist': 10,
    'left_hip': 11,
    'right_hip': 12,
    'left_knee': 13,
    'right_knee': 14,
    'left_ankle': 15,
    'right_ankle': 16
}

KEYPOINT_NAMES = (
    'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
    'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
    'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
    'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
  )

# Maps bones to a matplotlib color name.
KEYPOINT_EDGE_INDS_TO_COLOR = {
    #(0, 1): 'm',
    #(0, 2): 'c',
    #(1, 3): 'm',
    #(2, 4): 'c',
    #(0, 5): 'm',
    #(0, 6): 'c',
    (5, 7): 'm',
    (7, 9): 'm',
    (6, 8): 'c',
    (8, 10): 'c',
    (5, 6): 'y',
    (5, 11): 'm',
    (6, 12): 'c',
    (11, 12): 'y',
    (11, 13): 'm',
    (13, 15): 'm',
    (12, 14): 'c',
    (14, 16): 'c'
}

JOINT_ANGLE_TRIPLETS = {
    "left elbow": (5, 7, 9),
    "right elbow": (6, 8, 10),
    "left shoulder": (7, 5, 11),
    "right shoulder": (8, 6, 12),
    "left hip": (5, 11, 13),
    "right hip": (6, 12, 14),
    "left knee": (11, 13, 15),
    "right knee": (12, 14, 16),
  }


class BenchPressRepCounter:
  """Count full press repetitions from elbow flexion and extension angles."""

  def __init__(self, top_angle=150.0, bottom_angle=100.0):
    if bottom_angle >= top_angle:
      raise ValueError("bottom_angle must be less than top_angle")
    self.top_angle = top_angle
    self.bottom_angle = bottom_angle
    self.count = 0
    self._reached_bottom = False

  def reset(self):
    self.count = 0
    self._reached_bottom = False

  def update(self, elbow_angle):
    """Update the count using one frame's average elbow angle."""
    if elbow_angle is None:
      return self.count
    if elbow_angle <= self.bottom_angle:
      self._reached_bottom = True
    elif elbow_angle >= self.top_angle:
      if self._reached_bottom:
        self.count += 1
      self._reached_bottom = False
    return self.count

def _keypoints_and_edges_for_display(keypoints_with_scores,
                                     height,
                                     width,
                                     keypoint_threshold=0.11):
  """Returns high confidence keypoints and edges for visualization.

  Args:
    keypoints_with_scores: A numpy array with shape [1, 1, 17, 3] representing
      the keypoint coordinates and scores returned from the MoveNet model.
    height: height of the image in pixels.
    width: width of the image in pixels.
    keypoint_threshold: minimum confidence score for a keypoint to be
      visualized.

  Returns:
    A (keypoints_xy, edges_xy, edge_colors) containing:
      * the coordinates of all keypoints of all detected entities;
      * the coordinates of all skeleton edges of all detected entities;
      * the colors in which the edges should be plotted.
  """
  keypoints_all = []
  keypoint_edges_all = []
  edge_colors = []
  num_instances, _, _, _ = keypoints_with_scores.shape
  for idx in range(num_instances):
    kpts_x = keypoints_with_scores[0, idx, :, 1]
    kpts_y = keypoints_with_scores[0, idx, :, 0]
    kpts_scores = keypoints_with_scores[0, idx, :, 2]
    kpts_absolute_xy = np.stack(
        [width * np.array(kpts_x), height * np.array(kpts_y)], axis=-1)
    kpts_above_thresh_absolute = kpts_absolute_xy[
        kpts_scores > keypoint_threshold, :]
    keypoints_all.append(kpts_above_thresh_absolute)

    for edge_pair, color in KEYPOINT_EDGE_INDS_TO_COLOR.items():
      if (kpts_scores[edge_pair[0]] > keypoint_threshold and
          kpts_scores[edge_pair[1]] > keypoint_threshold):
        x_start = kpts_absolute_xy[edge_pair[0], 0]
        y_start = kpts_absolute_xy[edge_pair[0], 1]
        x_end = kpts_absolute_xy[edge_pair[1], 0]
        y_end = kpts_absolute_xy[edge_pair[1], 1]
        line_seg = np.array([[x_start, y_start], [x_end, y_end]])
        keypoint_edges_all.append(line_seg)
        edge_colors.append(color)
  if keypoints_all:
    keypoints_xy = np.concatenate(keypoints_all, axis=0)
  else:
    keypoints_xy = np.zeros((0, 17, 2))

  if keypoint_edges_all:
    edges_xy = np.stack(keypoint_edges_all, axis=0)
  else:
    edges_xy = np.zeros((0, 2, 2))
  return keypoints_xy, edges_xy, edge_colors


def draw_prediction_on_image(
    image, keypoints_with_scores, crop_region=None, close_figure=False,
    output_image_height=None):
  """Draws the keypoint predictions on image.

  Args:
    image: A numpy array with shape [height, width, channel] representing the
      pixel values of the input image.
    keypoints_with_scores: A numpy array with shape [1, 1, 17, 3] representing
      the keypoint coordinates and scores returned from the MoveNet model.
    crop_region: A dictionary that defines the coordinates of the bounding box
      of the crop region in normalized coordinates (see the init_crop_region
      function below for more detail). If provided, this function will also
      draw the bounding box on the image.
    output_image_height: An integer indicating the height of the output image.
      Note that the image aspect ratio will be the same as the input image.

  Returns:
    A numpy array with shape [out_height, out_width, channel] representing the
    image overlaid with keypoint predictions.
  """
  height, width, channel = image.shape
  aspect_ratio = float(width) / height
  fig, ax = plt.subplots(figsize=(12 * aspect_ratio, 12))
  # To remove the huge white borders
  fig.tight_layout(pad=0)
  ax.margins(0)
  ax.set_yticklabels([])
  ax.set_xticklabels([])
  plt.axis('off')

  im = ax.imshow(image)
  line_segments = LineCollection([], linewidths=(4), linestyle='solid')
  ax.add_collection(line_segments)
  # Turn off tick labels
  scat = ax.scatter([], [], s=60, color='#FF1493', zorder=3)

  (keypoint_locs, keypoint_edges,
   edge_colors) = _keypoints_and_edges_for_display(
       keypoints_with_scores, height, width)

  line_segments.set_segments(keypoint_edges)
  line_segments.set_color(edge_colors)
  if keypoint_edges.shape[0]:
    line_segments.set_segments(keypoint_edges)
    line_segments.set_color(edge_colors)
  if keypoint_locs.shape[0]:
    scat.set_offsets(keypoint_locs)

  if crop_region is not None:
    xmin = max(crop_region['x_min'] * width, 0.0)
    ymin = max(crop_region['y_min'] * height, 0.0)
    rec_width = min(crop_region['x_max'], 0.99) * width - xmin
    rec_height = min(crop_region['y_max'], 0.99) * height - ymin
    rect = patches.Rectangle(
        (xmin,ymin),rec_width,rec_height,
        linewidth=1,edgecolor='b',facecolor='none')
    ax.add_patch(rect)

  fig.canvas.draw()
  image_from_plot = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
  
  plt.close(fig)
  if output_image_height is not None:
    output_image_width = int(output_image_height / height * width)
    image_from_plot = cv2.resize(
        image_from_plot, dsize=(output_image_width, output_image_height),
         interpolation=cv2.INTER_CUBIC)
  return image_from_plot

# Confidence score to determine whether a keypoint prediction is reliable.
MIN_CROP_KEYPOINT_SCORE = 0.2

def init_crop_region(image_height, image_width):
  """Defines the default crop region.

  The function provides the initial crop region (pads the full image from both
  sides to make it a square image) when the algorithm cannot reliably determine
  the crop region from the previous frame.
  """
  if image_width > image_height:
    box_height = image_width / image_height
    box_width = 1.0
    y_min = (image_height / 2 - image_width / 2) / image_height
    x_min = 0.0
  else:
    box_height = 1.0
    box_width = image_height / image_width
    y_min = 0.0
    x_min = (image_width / 2 - image_height / 2) / image_width

  return {
    'y_min': y_min,
    'x_min': x_min,
    'y_max': y_min + box_height,
    'x_max': x_min + box_width,
    'height': box_height,
    'width': box_width
  }

def torso_visible(keypoints):
  """Checks whether there are enough torso keypoints.

  This function checks whether the model is confident at predicting one of the
  shoulders/hips which is required to determine a good crop region.
  """
  return ((keypoints[0, 0, KEYPOINT_DICT['left_hip'], 2] >
           MIN_CROP_KEYPOINT_SCORE or
          keypoints[0, 0, KEYPOINT_DICT['right_hip'], 2] >
           MIN_CROP_KEYPOINT_SCORE) and
          (keypoints[0, 0, KEYPOINT_DICT['left_shoulder'], 2] >
           MIN_CROP_KEYPOINT_SCORE or
          keypoints[0, 0, KEYPOINT_DICT['right_shoulder'], 2] >
           MIN_CROP_KEYPOINT_SCORE))

def determine_torso_and_body_range(
    keypoints, target_keypoints, center_y, center_x):
  """Calculates the maximum distance from each keypoints to the center location.

  The function returns the maximum distances from the two sets of keypoints:
  full 17 keypoints and 4 torso keypoints. The returned information will be
  used to determine the crop size. See determineCropRegion for more detail.
  """
  torso_joints = ['left_shoulder', 'right_shoulder', 'left_hip', 'right_hip']
  max_torso_yrange = 0.0
  max_torso_xrange = 0.0
  for joint in torso_joints:
    dist_y = abs(center_y - target_keypoints[joint][0])
    dist_x = abs(center_x - target_keypoints[joint][1])
    if dist_y > max_torso_yrange:
      max_torso_yrange = dist_y
    if dist_x > max_torso_xrange:
      max_torso_xrange = dist_x

  max_body_yrange = 0.0
  max_body_xrange = 0.0
  for joint in KEYPOINT_DICT.keys():
    if keypoints[0, 0, KEYPOINT_DICT[joint], 2] < MIN_CROP_KEYPOINT_SCORE:
      continue
    dist_y = abs(center_y - target_keypoints[joint][0]);
    dist_x = abs(center_x - target_keypoints[joint][1]);
    if dist_y > max_body_yrange:
      max_body_yrange = dist_y

    if dist_x > max_body_xrange:
      max_body_xrange = dist_x

  return [max_torso_yrange, max_torso_xrange, max_body_yrange, max_body_xrange]

def determine_crop_region(
      keypoints, image_height,
      image_width):
  """Determines the region to crop the image for the model to run inference on.

  The algorithm uses the detected joints from the previous frame to estimate
  the square region that encloses the full body of the target person and
  centers at the midpoint of two hip joints. The crop size is determined by
  the distances between each joints and the center point.
  When the model is not confident with the four torso joint predictions, the
  function returns a default crop which is the full image padded to square.
  """
  target_keypoints = {}
  for joint in KEYPOINT_DICT.keys():
    target_keypoints[joint] = [
      keypoints[0, 0, KEYPOINT_DICT[joint], 0] * image_height,
      keypoints[0, 0, KEYPOINT_DICT[joint], 1] * image_width
    ]

  if torso_visible(keypoints):
    center_y = (target_keypoints['left_hip'][0] +
                target_keypoints['right_hip'][0]) / 2;
    center_x = (target_keypoints['left_hip'][1] +
                target_keypoints['right_hip'][1]) / 2;

    (max_torso_yrange, max_torso_xrange,
      max_body_yrange, max_body_xrange) = determine_torso_and_body_range(
          keypoints, target_keypoints, center_y, center_x)

    crop_length_half = np.amax(
        [max_torso_xrange * 1.9, max_torso_yrange * 1.9,
          max_body_yrange * 1.2, max_body_xrange * 1.2])

    tmp = np.array(
        [center_x, image_width - center_x, center_y, image_height - center_y])
    crop_length_half = np.amin(
        [crop_length_half, np.amax(tmp)]);

    crop_corner = [center_y - crop_length_half, center_x - crop_length_half];

    if crop_length_half > max(image_width, image_height) / 2:
      return init_crop_region(image_height, image_width)
    else:
      crop_length = crop_length_half * 2;
      return {
        'y_min': crop_corner[0] / image_height,
        'x_min': crop_corner[1] / image_width,
        'y_max': (crop_corner[0] + crop_length) / image_height,
        'x_max': (crop_corner[1] + crop_length) / image_width,
        'height': (crop_corner[0] + crop_length) / image_height -
            crop_corner[0] / image_height,
        'width': (crop_corner[1] + crop_length) / image_width -
            crop_corner[1] / image_width
      }
  else:
    return init_crop_region(image_height, image_width)

def crop_and_resize(image, crop_region, crop_size):
  """Crops and resize the image to prepare for the model input."""
  boxes=[[crop_region['y_min'], crop_region['x_min'],
          crop_region['y_max'], crop_region['x_max']]]
  output_image = tf.image.crop_and_resize(
      image, box_indices=[0], boxes=boxes, crop_size=crop_size)
  return output_image

def run_inference(movenet, image, crop_region, crop_size):
  """Runs model inference on the cropped region.

  The function runs the model inference on the cropped region and updates the
  model output to the original image coordinate system.
  """
  image_height, image_width, _ = image.shape
  input_image = crop_and_resize(
    tf.expand_dims(image, axis=0), crop_region, crop_size=crop_size)
  # Run model inference.
  keypoints_with_scores = movenet(input_image)
  # Update the coordinates.
  for idx in range(17):
    keypoints_with_scores[0, 0, idx, 0] = (
        crop_region['y_min'] * image_height +
        crop_region['height'] * image_height *
        keypoints_with_scores[0, 0, idx, 0]) / image_height
    keypoints_with_scores[0, 0, idx, 1] = (
        crop_region['x_min'] * image_width +
        crop_region['width'] * image_width *
        keypoints_with_scores[0, 0, idx, 1]) / image_width
  return keypoints_with_scores





class MoveNet:
  """Estimate poses in images, GIFs, and videos using a TensorFlow Lite model."""

  VIDEO_EXTENSIONS = {".avi", ".m4v", ".mkv", ".mov", ".mp4"}

  def __init__(self, model_path=None, input_size=256, confidence_threshold=0.2,
               rep_top_angle=150.0, rep_bottom_angle=100.0,
               display_angle="left elbow"):
    self.model_path = Path(model_path) if model_path else Path(__file__).with_name("model.tflite")
    if not self.model_path.is_file():
      raise FileNotFoundError(f"MoveNet model not found: {self.model_path}")
    if display_angle not in JOINT_ANGLE_TRIPLETS:
      valid_angles = ", ".join(JOINT_ANGLE_TRIPLETS)
      raise ValueError(f"display_angle must be one of: {valid_angles}")

    self.input_size = input_size
    self.confidence_threshold = confidence_threshold
    self.display_angle = display_angle
    self.rep_counter = BenchPressRepCounter(
      top_angle=rep_top_angle, bottom_angle=rep_bottom_angle)
    self.interpreter = tf.lite.Interpreter(model_path=str(self.model_path))
    self.interpreter.allocate_tensors()
    self.input_details = self.interpreter.get_input_details()
    self.output_details = self.interpreter.get_output_details()

  @property
  def rep_count(self):
    """Number of full bench-press repetitions detected in the last video."""
    return self.rep_counter.count

  def _run_model(self, input_image):
    input_image = tf.cast(input_image, dtype=tf.uint8)
    self.interpreter.set_tensor(
        self.input_details[0]["index"], input_image.numpy())
    self.interpreter.invoke()
    return self.interpreter.get_tensor(self.output_details[0]["index"])

  def predict(self, image):
    """Return MoveNet keypoints for a single RGB image."""
    image = tf.convert_to_tensor(image)
    if image.shape.rank == 3:
      image = tf.expand_dims(image, axis=0)
    input_image = tf.image.resize_with_pad(
        image, self.input_size, self.input_size)
    return self._run_model(input_image)

  def process_image(self, image_path, output_path):
    """Estimate and draw a pose for an image, saving the annotated image."""
    image = tf.io.decode_image(
        tf.io.read_file(str(image_path)), channels=3, expand_animations=False)
    keypoints = self.predict(image)
    annotated_image = cv2.cvtColor(image.numpy(), cv2.COLOR_RGB2BGR)
    self._annotate_frame(annotated_image, keypoints)
    if not cv2.imwrite(str(output_path), annotated_image):
      raise OSError(f"Could not write output image: {output_path}")
    return keypoints

  def calculate_joint_angles(self, keypoints, image_width, image_height):
    """Return confident joint angles in degrees, keyed by joint name."""
    angles = {}
    for joint_name, (point_a, vertex, point_c) in JOINT_ANGLE_TRIPLETS.items():
      point_indices = (point_a, vertex, point_c)
      if any(keypoints[0, 0, index, 2] <= self.confidence_threshold
             for index in point_indices):
        continue

      points = []
      for index in point_indices:
        y, x = keypoints[0, 0, index, :2]
        points.append(np.array([float(x) * image_width, float(y) * image_height]))

      vector_a = points[0] - points[1]
      vector_c = points[2] - points[1]
      denominator = np.linalg.norm(vector_a) * np.linalg.norm(vector_c)
      if denominator == 0:
        continue
      cosine = np.dot(vector_a, vector_c) / denominator
      angles[joint_name] = float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
    return angles

  def _annotate_frame(self, frame, keypoints, rep_count=None):
    height, width = frame.shape[:2]
    points = []
    scores = []
    for keypoint_index in range(17):
      y, x, score = keypoints[0, 0, keypoint_index]
      x = int(np.clip(round(float(x) * width), 0, width - 1))
      y = int(np.clip(round(float(y) * height), 0, height - 1))
      points.append((x, y))
      scores.append(float(score))

    selected_joints = set(JOINT_ANGLE_TRIPLETS[self.display_angle])
    edge_colors = {
        "m": (255, 0, 255),
        "c": (255, 255, 0),
        "y": (0, 255, 255),
    }
    for (start, end), color in KEYPOINT_EDGE_INDS_TO_COLOR.items():
      if (start in selected_joints and end in selected_joints and
          scores[start] > self.confidence_threshold and
          scores[end] > self.confidence_threshold):
        cv2.line(frame, points[start], points[end], edge_colors[color], 2)

    for keypoint_index in sorted(selected_joints):
      x, y = points[keypoint_index]
      score = scores[keypoint_index]
      if score <= self.confidence_threshold:
        continue

      cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)
      label = f"{KEYPOINT_NAMES[keypoint_index]} x:{x} y:{y} z:{score:.2f}"
      text_size, baseline = cv2.getTextSize(
          label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
      label_x = min(x + 6, max(0, width - text_size[0] - 4))
      label_y = max(text_size[1] + 2, y - 6)
      cv2.rectangle(
          frame,
          (label_x - 2, label_y - text_size[1] - 2),
          (label_x + text_size[0] + 2, label_y + baseline),
          (0, 0, 0),
          cv2.FILLED,
      )
      cv2.putText(
          frame, label, (label_x, label_y), cv2.FONT_HERSHEY_SIMPLEX,
          0.4, (255, 255, 255), 1, cv2.LINE_AA)

    angle = self.calculate_joint_angles(keypoints, width, height).get(
      self.display_angle)
    if angle is not None:
      cv2.putText(
        frame, f"{self.display_angle}: {angle:.1f} deg", (12, 60),
        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)

    if rep_count is not None:
      cv2.putText(
          frame, f"Bench press reps: {rep_count}", (12, 30),
          cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
    return frame

  def process_gif(self, gif_path, output_path):
    """Track a pose through a GIF and save the annotated animation."""
    frames = tf.image.decode_gif(tf.io.read_file(str(gif_path)))
    num_frames, image_height, image_width, _ = frames.shape
    crop_region = init_crop_region(image_height, image_width)
    output_images = []

    for frame_index in range(num_frames):
      frame = frames[frame_index]
      keypoints = run_inference(
          self._run_model, frame, crop_region,
          crop_size=[self.input_size, self.input_size])
      frame_bgr = cv2.cvtColor(frame.numpy(), cv2.COLOR_RGB2BGR)
      self._annotate_frame(frame_bgr, keypoints)
      output_images.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
      crop_region = determine_crop_region(
          keypoints, image_height, image_width)

    imageio.mimsave(str(output_path), np.stack(output_images), duration=100)
    return output_path

  def process_video(self, video_path, output_path):
    """Track poses frame by frame and save a labeled video."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
      raise OSError(f"Could not open input video: {video_path}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
      capture.release()
      raise ValueError(f"Input video has invalid dimensions: {video_path}")

    output_path = Path(output_path)
    codec = "XVID" if output_path.suffix.lower() == ".avi" else "mp4v"
    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*codec),
        fps if fps > 0 else 30.0, (width, height))
    if not writer.isOpened():
      capture.release()
      raise OSError(f"Could not create output video: {output_path}")

    crop_region = init_crop_region(height, width)
    self.rep_counter.reset()
    frames_written = 0
    try:
      while True:
        has_frame, frame = capture.read()
        if not has_frame:
          break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        keypoints = run_inference(
            self._run_model, tf.convert_to_tensor(frame_rgb), crop_region,
            crop_size=[self.input_size, self.input_size])
        angles = self.calculate_joint_angles(keypoints, width, height)
        elbow_angles = [
          angles[name] for name in ("left elbow", "right elbow")
          if name in angles
        ]
        elbow_angle = float(np.mean(elbow_angles)) if elbow_angles else None
        self.rep_counter.update(elbow_angle)
        self._annotate_frame(frame, keypoints, rep_count=self.rep_count)
        writer.write(frame)
        crop_region = determine_crop_region(keypoints, height, width)
        frames_written += 1
    finally:
      capture.release()
      writer.release()

    if frames_written == 0:
      raise ValueError(f"Input video contains no readable frames: {video_path}")
    return output_path

  def run(self, input_path, output_path=None):
    """Process an image, GIF, or video; return keypoints for still images."""
    input_path = Path(input_path)
    if output_path is None:
      output_suffix = ".mp4" if input_path.suffix.lower() in self.VIDEO_EXTENSIONS else input_path.suffix
      output_path = input_path.with_name(
          f"{input_path.stem}_movenet{output_suffix}")
    output_path = Path(output_path)

    if input_path.suffix.lower() == ".gif":
      return self.process_gif(input_path, output_path)
    if input_path.suffix.lower() in self.VIDEO_EXTENSIONS:
      return self.process_video(input_path, output_path)
    return self.process_image(input_path, output_path)


def main():
  parser = argparse.ArgumentParser(description="Run MoveNet pose estimation.")
  parser.add_argument("input", help="Path to an image, GIF, or video")
  parser.add_argument("--output", help="Path for the annotated result")
  parser.add_argument("--model", help="Path to a TensorFlow Lite model")
  parser.add_argument("--input-size", type=int, default=256)
  parser.add_argument(
      "--angle", choices=JOINT_ANGLE_TRIPLETS, default="left elbow",
      help="Joint angle and related joints to display")
  args = parser.parse_args()

  movenet = MoveNet(
      model_path=args.model, input_size=args.input_size,
      display_angle=args.angle)
  result = movenet.run(args.input, args.output)
  output_path = args.output or str(
      Path(args.input).with_name(
          f"{Path(args.input).stem}_movenet{Path(args.input).suffix}"))
  print(f"Saved annotated output to: {output_path}")
  if Path(args.input).suffix.lower() in MoveNet.VIDEO_EXTENSIONS:
    print(f"Bench press reps: {movenet.rep_count}")
  if isinstance(result, np.ndarray):
    print(f"Detected keypoints with shape: {result.shape}")


if __name__ == "__main__":
  main()