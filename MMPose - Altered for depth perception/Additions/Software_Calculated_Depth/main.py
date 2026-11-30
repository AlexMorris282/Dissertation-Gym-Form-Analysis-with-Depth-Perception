from MMPose_video import MMPoseVideo 

# user_measurements = {
#     "head_top-neck_bottom": 25,
#     "neck_bottom-right_shoulder": 15,
#     "neck_bottom-left_shoulder": 15,
#     "right_shoulder-right_elbow": 25,
#     "right_elbow-right_wrist": 30,
#     "left_shoulder-left_elbow": 25,
#     "left_elbow-left_wrist": 30,
#     "right_shoulder-right_hip": 70,
#     "left_shoulder-left_hip": 70,
#     "right_hip-right_knee": 50,
#     "right_knee-right_ankle": 50,
#     "left_hip-left_knee": 50,
#     "left_knee-left_ankle": 50,
#     "left_hip-right_hip": 20,
# }

# Chat GPT's measurements for a 5'10" male
user_measurements = {
  "head_top-neck_bottom": 19.1,
  "neck_bottom-right_shoulder": 15,
  "neck_bottom-left_shoulder": 15,

  "right_shoulder-right_elbow": 30.6,
  "right_elbow-right_wrist": 27.9,
  "left_shoulder-left_elbow": 30.6,
  "left_elbow-left_wrist": 27.9,

  "right_shoulder-right_hip": 53.3,
  "left_shoulder-left_hip": 53.3,

  "right_hip-right_knee": 41.3,
  "right_knee-right_ankle": 43.9,
  "left_hip-left_knee": 41.3,
  "left_knee-left_ankle": 43.9,

  "left_hip-right_hip": 20,
}

if __name__ == "__main__":
    MMPoseVideo(video_path="../test2.mp4", 
                user_measurements=user_measurements, 
                baseline_measurement="left_hip-right_hip")