from collections import deque
from math import hypot, sqrt
from pathlib import Path

import cv2
import mmpose
from mmengine import Config
from ..depth_anything import DepthAnythingV2Wrapper
from mmpose.apis import MMPoseInferencer
from mmpose.datasets.datasets.body.aic_dataset import AicDataset


def _set_aic_metainfo_path():
    package_dir = Path(mmpose.__file__).resolve().parent
    config_paths = (
        package_dir.parent / "configs" / "_base_" / "datasets" / "aic.py",
        package_dir / ".mim" / "configs" / "_base_" / "datasets" / "aic.py",
    )
    config_path = next((path for path in config_paths if path.is_file()), None)
    if config_path is None:
        raise FileNotFoundError(
            "Could not locate MMPose's AIC metainfo config. Checked: "
            + ", ".join(str(path) for path in config_paths)
        )

    AicDataset.METAINFO = Config.fromfile(str(config_path)).dataset_info


class MMPoseVideo_With_Monocular_Depth:
    """Run MMPose pose estimation on a video and print frame keypoints."""

    baseline_measurement = "left_hip-right_hip"

    displayed_label_keypoints = { # the keypoints for which to display the 3D coordinate labels
        "right_hip",
        "left_hip",
        "left_shoulder",
        "neck",
        "head_top",
        "right_shoulder",
        "right_elbow",
        "right_wrist",
        "left_elbow",
        "left_wrist",
        "right_knee",
        "right_ankle",
        "left_knee",
        "left_ankle",

    }

    keypoint_names = (
        "Right Shoulder",
        "Right Elbow",
        "Right Wrist",
        "Left Shoulder",
        "Left Elbow",
        "Left Wrist",
        "Right Hip",
        "Right Knee",
        "Right Ankle",
        "Left Hip",
        "Left Knee",
        "Left Ankle",
        "Head Top",
        "Neck",
    )
    measurement_keypoint_indices = {
        name.lower().replace(" ", "_"): index
        for index, name in enumerate(keypoint_names)
    }
    measurement_keypoint_indices["neck_bottom"] = measurement_keypoint_indices[
        "neck"
    ]

    def __init__(
        self,
        video_path,
        user_measurements,
        show=True,
        pred_out_dir="predictions",
        vis_out_dir="visualisations",
        device="cpu",
        baseline_measurement=None, # the joint pair used to determine the scale factor
    ):
        self.video_path = video_path
        self.user_measurements = user_measurements
        if baseline_measurement is not None:
            self.baseline_measurement = baseline_measurement
        if self.baseline_measurement not in user_measurements:
            raise ValueError(
                f"user_measurements must include the baseline "
                f"{self.baseline_measurement!r}."
            )
        self.measurement_pairs = {}
        for measurement_name in user_measurements:
            if float(user_measurements[measurement_name]) <= 0:
                raise ValueError(
                    f"Measurement {measurement_name!r} must be greater "
                    "than zero."
                )
            points = measurement_name.split("-")
            if len(points) != 2:
                raise ValueError(
                    f"Measurement {measurement_name!r} must name two points "
                    "separated by '-'."
                )
            try:
                self.measurement_pairs[measurement_name] = tuple(
                    self.measurement_keypoint_indices[point]
                    for point in points
                )
            except KeyError as error:
                raise ValueError(
                    f"Unknown AIC keypoint {error.args[0]!r} in measurement "
                    f"{measurement_name!r}."
                ) from error
        self.show = show
        self.pred_out_dir = pred_out_dir
        self.vis_out_dir = vis_out_dir
        _set_aic_metainfo_path()
        self.inferencer = MMPoseInferencer(
            pose2d="td-hm_hrnet-w32_8xb64-210e_aic-256x192",
            det_model="whole_image",
            device=device,
        )
        self.frame_count = self.run()

    def run(self):
        """Process video and store distances and per-measurement scale factors."""
        result_generator = self.inferencer(
            self.video_path,
            show=False,
            pred_out_dir=self.pred_out_dir,
            vis_out_dir="",
            return_vis=True,
        )

        frame_count = 0
        self.pixel_distances = {}
        self.planar_distances = {}
        self.euclidean_distances = {}
        self.z_distances = {}
        self.coordinates = {}
        self.pair_coordinates = {}
        self.scale_factors = {}
        video_writer = None
        depth_video = None
        depth_estimator = None
        display_started = False

        try:
            if self.show:
                depth_estimator = DepthAnythingV2Wrapper()
                depth_video = cv2.VideoCapture(self.video_path)
                if not depth_video.isOpened():
                    raise RuntimeError(
                        f"Could not open video for depth inference: "
                        f"{self.video_path}"
                    )

            for result in result_generator:
                frame_count += 1
                predictions = result["predictions"]
                visualizations = result["visualization"]
                depth_visualization = None
                if depth_estimator is not None and depth_video is not None:
                    frame_read, source_frame = depth_video.read()
                    if not frame_read:
                        raise RuntimeError(
                            "Could not read source video frame "
                            f"{frame_count} for depth inference."
                        )
                    depth_map = depth_estimator.infer_image(source_frame)
                    normalized_depth = cv2.normalize(
                        depth_map,
                        None,
                        0,
                        255,
                        cv2.NORM_MINMAX,
                        cv2.CV_8U,
                    )
                    depth_visualization = cv2.applyColorMap(
                        normalized_depth,
                        cv2.COLORMAP_INFERNO,
                    )
                frame_pixel_distances = {}
                frame_planar_distances = {}
                frame_euclidean_distances = {}
                frame_z_distances = {}
                frame_coordinates = {}
                frame_pair_coordinates = {}
                frame_scale_factors = {}

                print(f"\n========== FRAME {frame_count} ==========")

                if not predictions or not predictions[0]:
                    print("No person detected")
                else:
                    for person_number, person in enumerate(predictions[0], 1):
                        keypoints = person["keypoints"]
                        pixel_distances = {
                            measurement_name: hypot(
                                float(keypoints[first_index][0])
                                - float(keypoints[second_index][0]),
                                float(keypoints[first_index][1])
                                - float(keypoints[second_index][1]),
                            )
                            for measurement_name, (first_index, second_index)
                            in self.measurement_pairs.items()
                        }
                        frame_pixel_distances[person_number] = pixel_distances

                        baseline_pixels = pixel_distances[
                            self.baseline_measurement
                        ]
                        if baseline_pixels > 0:
                            scale_factor = (
                                float(self.user_measurements[
                                    self.baseline_measurement
                                ])
                                / baseline_pixels
                            )
                            person_scale_factors = {
                                measurement_name: scale_factor
                                for measurement_name in pixel_distances
                            }
                            planar_distances = {
                                measurement_name: pixel_distance * scale_factor
                                for measurement_name, pixel_distance
                                in pixel_distances.items()
                            }
                        else:
                            person_scale_factors = {
                                measurement_name: None
                                for measurement_name in pixel_distances
                            }
                            planar_distances = {
                                measurement_name: None
                                for measurement_name in pixel_distances
                            }

                        z_distances = {}
                        euclidean_distances = {}
                        coordinates = {}
                        for measurement_name, planar_distance in (
                            planar_distances.items()
                        ):
                            if planar_distance is None:
                                z_distances[measurement_name] = None
                                euclidean_distances[measurement_name] = None
                                coordinates[measurement_name] = {
                                    "x": None,
                                    "y": None,
                                    "z": None,
                                }
                                continue

                            first_index, second_index = (
                                self.measurement_pairs[measurement_name]
                            )
                            coordinate_scale = person_scale_factors[
                                measurement_name
                            ]
                            delta_x = (
                                float(keypoints[second_index][0])
                                - float(keypoints[first_index][0])
                            ) * coordinate_scale
                            delta_y = (
                                float(keypoints[second_index][1])
                                - float(keypoints[first_index][1])
                            ) * coordinate_scale

                            target_distance = float(
                                self.user_measurements[measurement_name]
                            )
                            remaining_squared = (
                                target_distance ** 2 - planar_distance ** 2
                            )
                            tolerance = 1e-9 * max(
                                target_distance ** 2,
                                planar_distance ** 2,
                                1.0,
                            )
                            if remaining_squared < -tolerance:
                                z_distances[measurement_name] = None
                                euclidean_distances[measurement_name] = None
                                coordinates[measurement_name] = {
                                    "x": delta_x,
                                    "y": delta_y,
                                    "z": None,
                                }
                                continue

                            z_distance = sqrt(max(remaining_squared, 0.0))
                            z_distances[measurement_name] = z_distance
                            coordinates[measurement_name] = {
                                "x": delta_x,
                                "y": delta_y,
                                "z": z_distance,
                            }
                            euclidean_distances[measurement_name] = hypot(
                                planar_distance,
                                z_distance,
                            )

                        frame_planar_distances[person_number] = (
                            planar_distances
                        )
                        frame_z_distances[person_number] = z_distances
                        frame_pair_coordinates[person_number] = coordinates
                        frame_coordinates[person_number] = (
                            self._reconstruct_joint_coordinates(
                                keypoints,
                                z_distances,
                                scale_factor if baseline_pixels > 0 else None,
                            )
                        )
                        frame_euclidean_distances[person_number] = (
                            euclidean_distances
                        )
                        frame_scale_factors[person_number] = (
                            person_scale_factors
                        )

                        print(f"\nPerson {person_number}:")
                        for measurement_name, distance in euclidean_distances.items():
                            scale_factor = person_scale_factors[
                                measurement_name
                            ]
                            if distance is None:
                                print(
                                    f"{measurement_name}: cannot satisfy "
                                    "specified 3D distance with this scale "
                                    "factor."
                                )
                            else:
                                print(
                                    f"{measurement_name}: 3D distance="
                                    f"{distance:.2f}, Z="
                                    f"{z_distances[measurement_name]:.2f}, "
                                    f"scale={scale_factor:.6f} units/pixel"
                                )

                if len(visualizations) != 1:
                    raise RuntimeError(
                        "Expected one visualization frame per video result."
                    )
                frame = cv2.cvtColor(
                    visualizations[0],
                    cv2.COLOR_RGB2BGR,
                )
                occupied_label_boxes = self._draw_pair_delta_labels(
                    frame,
                    predictions[0] if predictions else [],
                    frame_pair_coordinates,
                )
                self._draw_joint_coordinate_labels(
                    frame,
                    predictions[0] if predictions else [],
                    frame_coordinates,
                    occupied_label_boxes,
                )

                if video_writer is None:
                    video_info = self.inferencer.inferencer.video_info
                    fps = video_info["fps"]
                    if fps <= 0:
                        raise RuntimeError(
                            f"Invalid source video frame rate: {fps}."
                        )

                    output_path = Path(self.vis_out_dir)
                    if output_path.suffix:
                        output_path.parent.mkdir(
                            parents=True,
                            exist_ok=True,
                        )
                    else:
                        output_path.mkdir(parents=True, exist_ok=True)
                        output_path /= Path(self.video_path).name

                    video_writer = cv2.VideoWriter(
                        str(output_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        fps,
                        (frame.shape[1], frame.shape[0]),
                    )
                    if not video_writer.isOpened():
                        raise RuntimeError(
                            f"Could not open video writer for {output_path}."
                        )

                video_writer.write(frame)
                if self.show:
                    cv2.imshow("MMPose video", frame)
                    cv2.imshow("Depth Anything V2", depth_visualization)
                    cv2.waitKey(1)
                    display_started = True

                self.pixel_distances[frame_count] = frame_pixel_distances
                self.planar_distances[frame_count] = frame_planar_distances
                self.z_distances[frame_count] = frame_z_distances
                self.euclidean_distances[frame_count] = frame_euclidean_distances
                self.scale_factors[frame_count] = frame_scale_factors
                self.coordinates[frame_count] = frame_coordinates
                self.pair_coordinates[frame_count] = frame_pair_coordinates
        finally:
            if video_writer is not None:
                video_writer.release()
            if depth_video is not None:
                depth_video.release()
            if display_started:
                cv2.destroyWindow("MMPose video")
                cv2.destroyWindow("Depth Anything V2")

        print("\nVideo processing complete!")
        print(f"Total frames processed: {frame_count}")
        return frame_count

    def _reconstruct_joint_coordinates(
        self,
        keypoints,
        pair_z_distances,
        scale_factor,
    ):
        """Accumulate pairwise Z offsets from the left-hip Z=0 anchor."""
        coordinates = {}
        for index, name in enumerate(self.keypoint_names):
            point = keypoints[index]
            coordinates[name] = {
                "x": (
                    None
                    if scale_factor is None
                    else float(point[0]) * scale_factor
                ),
                "y": (
                    None
                    if scale_factor is None
                    else float(point[1]) * scale_factor
                ),
                "z": None,
            }

        root_index = self.measurement_keypoint_indices["left_hip"]
        z_by_index = {root_index: 0.0}
        adjacency = {index: [] for index in range(len(self.keypoint_names))}
        for measurement_name, (first_index, second_index) in (
            self.measurement_pairs.items()
        ):
            z_distance = pair_z_distances[measurement_name]
            z_delta = 0.0 if z_distance is None else z_distance
            # The stored offset is from the first joint to the second.
            adjacency[first_index].append((second_index, z_delta))
            adjacency[second_index].append((first_index, -z_delta))

        pending = deque([root_index])
        while pending:
            current_index = pending.popleft()
            for neighbor_index, z_delta in adjacency[current_index]:
                if neighbor_index in z_by_index:
                    continue
                z_by_index[neighbor_index] = (
                    z_by_index[current_index] + z_delta
                )
                pending.append(neighbor_index)

        for index, name in enumerate(self.keypoint_names):
            coordinates[name]["z"] = z_by_index.get(index, 0.0)
        return coordinates

    def _draw_joint_coordinate_labels(
        self,
        frame,
        people,
        joint_coordinates,
        occupied_label_boxes=(),
    ):
        padding = 3
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.35
        thickness = 1
        frame_height, frame_width = frame.shape[:2]
        placed_boxes = list(occupied_label_boxes)
        occupied_box_count = len(placed_boxes)

        for person_number, person in enumerate(people, 1):
            keypoints = person["keypoints"]
            for index, name in enumerate(self.keypoint_names):
                if name.lower().replace(" ", "_") not in (
                    self.displayed_label_keypoints
                ):
                    continue
                point = keypoints[index]
                coordinates = joint_coordinates[person_number][name]
                values = {
                    axis: "N/A" if value is None else f"{value:.1f}"
                    for axis, value in coordinates.items()
                }
                lines = (
                    name,
                    f"X: {values['x']} Y: {values['y']} Z: {values['z']}",
                )
                text_sizes = [
                    cv2.getTextSize(line, font, font_scale, thickness)
                    for line in lines
                ]
                text_width = max(size[0][0] for size in text_sizes)
                line_height = max(
                    size[0][1] + size[1] for size in text_sizes
                )
                box_width = text_width + padding * 2
                box_height = line_height * len(lines) + padding * 2
                if box_width > frame_width or box_height > frame_height:
                    continue

                x, y = int(float(point[0])), int(float(point[1]))
                step = max(8, min(box_height // 2, 20))
                x_positions = list(
                    range(0, frame_width - box_width + 1, step)
                )
                y_positions = list(
                    range(0, frame_height - box_height + 1, step)
                )
                if x_positions[-1] != frame_width - box_width:
                    x_positions.append(frame_width - box_width)
                if y_positions[-1] != frame_height - box_height:
                    y_positions.append(frame_height - box_height)
                candidates = [
                    (left, top)
                    for top in y_positions
                    for left in x_positions
                ]
                candidates.sort(
                    key=lambda position: (
                        position[0] + box_width / 2 - x
                    ) ** 2
                    + (position[1] + box_height / 2 - y) ** 2
                )
                top_left = next(
                    (
                        position
                        for position in candidates
                        if all(
                            position[0] + box_width <= placed[0]
                            or placed[0] + placed[2] <= position[0]
                            or position[1] + box_height <= placed[1]
                            or placed[1] + placed[3] <= position[1]
                            for placed in placed_boxes
                        )
                    ),
                    None,
                )
                if top_left is None:
                    continue
                placed_boxes.append(
                    (top_left[0], top_left[1], box_width, box_height)
                )
                bottom_right = (
                    top_left[0] + box_width,
                    top_left[1] + box_height,
                )
                cv2.rectangle(frame, top_left, bottom_right, (255, 255, 255), -1)
                for line_number, (line, (size, _baseline)) in enumerate(
                    zip(lines, text_sizes)
                ):
                    line_origin = (
                        top_left[0] + padding,
                        top_left[1]
                        + padding
                        + size[1]
                        + line_number * line_height,
                    )
                    cv2.putText(
                        frame,
                        line,
                        line_origin,
                        font,
                        font_scale,
                        (0, 0, 0),
                        thickness,
                        cv2.LINE_AA,
                    )

        return placed_boxes[occupied_box_count:]

    def _draw_pair_delta_labels(self, frame, people, pair_coordinates):
        labels = []
        padding = 4
        for person_number, person in enumerate(people, 1):
            keypoints = person["keypoints"]
            for measurement_name, (first_index, second_index) in (
                self.measurement_pairs.items()
            ):
                if not all(
                    self.keypoint_names[index]
                    .lower()
                    .replace(" ", "_")
                    in self.displayed_label_keypoints
                    for index in (first_index, second_index)
                ):
                    continue
                first_point = keypoints[first_index]
                second_point = keypoints[second_index]
                midpoint = (
                    int((float(first_point[0]) + float(second_point[0])) / 2),
                    int((float(first_point[1]) + float(second_point[1])) / 2),
                )
                pair_delta = pair_coordinates[person_number][measurement_name]
                delta_x = pair_delta["x"]
                delta_y = pair_delta["y"]
                delta_z = pair_delta["z"]
                if delta_x is None or delta_y is None:
                    delta_label = "dX: N/A  dY: N/A  dZ: N/A"
                    distance_label = "Euclidean 3D: N/A"
                else:
                    z_label = "0.0" if delta_z is None else f"{delta_z:.1f}"
                    delta_label = (
                        f"dX: {delta_x:.1f}  "
                        f"dY: {delta_y:.1f}  "
                        f"dZ: {z_label}"
                    )
                    if delta_z is None:
                        distance_label = "Euclidean 3D: "f"{sqrt(delta_x ** 2 + delta_y ** 2):.1f}"
                    else:
                        distance_label = (
                            "Euclidean 3D: "
                            f"{sqrt(delta_x ** 2 + delta_y ** 2 + delta_z ** 2):.1f}"
                        )
                label_lines = (
                    (measurement_name.replace("_", " "), (0, 255, 255)),
                    (delta_label, (0, 255, 255)),
                    (distance_label, (0, 165, 255)),
                )

                text_sizes = [
                    cv2.getTextSize(
                        line,
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        1,
                    )
                    for line, _color in label_lines
                ]
                text_width = max(size[0][0] for size in text_sizes)
                line_height = max(
                    size[0][1] + size[1] for size in text_sizes
                )
                box_width = text_width + padding * 2
                box_height = line_height * len(label_lines) + padding * 2
                labels.append(
                    (
                        midpoint,
                        label_lines,
                        text_sizes,
                        line_height,
                        box_width,
                        box_height,
                    )
                )

        frame_height, frame_width = frame.shape[:2]
        placed_boxes = []
        for (
            midpoint,
            label_lines,
            text_sizes,
            line_height,
            box_width,
            box_height,
        ) in labels:
            if box_width > frame_width or box_height > frame_height:
                raise RuntimeError(
                    "A measurement label is larger than the video frame."
                )

            step = max(8, min(box_height // 2, 20))
            x_positions = list(range(0, frame_width - box_width + 1, step))
            y_positions = list(range(0, frame_height - box_height + 1, step))
            if not x_positions or x_positions[-1] != frame_width - box_width:
                x_positions.append(frame_width - box_width)
            if not y_positions or y_positions[-1] != frame_height - box_height:
                y_positions.append(frame_height - box_height)

            candidates = [
                (x, y)
                for y in y_positions
                for x in x_positions
            ]
            candidates.sort(
                key=lambda position: (
                    (position[0] + box_width / 2 - midpoint[0]) ** 2
                    + (position[1] + box_height / 2 - midpoint[1]) ** 2
                )
            )
            top_left = next(
                (
                    position
                    for position in candidates
                    if all(
                        position[0] + box_width <= placed[0]
                        or placed[0] + placed[2] <= position[0]
                        or position[1] + box_height <= placed[1]
                        or placed[1] + placed[3] <= position[1]
                        for placed in placed_boxes
                    )
                ),
                None,
            )
            if top_left is None:
                raise RuntimeError(
                    "Could not place all measurement labels without overlap "
                    "in the current video frame."
                )

            placed_boxes.append(
                (top_left[0], top_left[1], box_width, box_height)
            )
            bottom_right = (
                top_left[0] + box_width,
                top_left[1] + box_height,
            )
            cv2.rectangle(frame, top_left, bottom_right, (0, 0, 0), -1)
            for line_number, ((line, color), (size, _baseline)) in enumerate(
                zip(label_lines, text_sizes)
            ):
                line_origin = (
                    top_left[0] + padding,
                    top_left[1]
                    + padding
                    + size[1]
                    + line_number * line_height,
                )
                cv2.putText(
                    frame,
                    line,
                    line_origin,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    1,
                    cv2.LINE_AA,
                )
        return placed_boxes
