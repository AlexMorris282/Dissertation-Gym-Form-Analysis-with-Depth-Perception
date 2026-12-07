from MMPose_Altered_for_depth_perception.Additions.Software_Calculated_Depth.MMPose_video import MMPoseVideo 
from MMPose_Altered_for_depth_perception.Additions.Monocular_Depth.MMPose_video_with_Monocular_depth import MMPoseVideo_With_Monocular_Depth as MMPoseVideo_Deep_Anything
from MMPose_Altered_for_depth_perception.Additions.ZoeDepth.MMPose_ZoeDepth import MMPoseVideo as MMPoseVideo_ZoeDepth
import cv2
import torch


# My measured values in cm for myself (5'10" male)
user_measurements = {
    "head_top-neck_bottom": 23,
    "neck_bottom-right_shoulder": 20,
    "neck_bottom-left_shoulder": 20,
    "right_shoulder-right_elbow": 35,
    "right_elbow-right_wrist": 25,
    "left_shoulder-left_elbow": 35,
    "left_elbow-left_wrist": 25,
    "right_shoulder-right_hip": 50,
    "left_shoulder-left_hip": 50,
    "right_hip-right_knee": 48,
    "right_knee-right_ankle": 43,
    "left_hip-left_knee": 48,
    "left_knee-left_ankle": 43,
    "left_hip-right_hip": 25,
}

# Chat GPT's measurements for a 5'10" male
# user_measurements = {
#   "head_top-neck_bottom": 19.1,
#   "neck_bottom-right_shoulder": 15,
#   "neck_bottom-left_shoulder": 15,

#   "right_shoulder-right_elbow": 30.6,
#   "right_elbow-right_wrist": 27.9,
#   "left_shoulder-left_elbow": 30.6,
#   "left_elbow-left_wrist": 27.9,

#   "right_shoulder-right_hip": 53.3,
#   "left_shoulder-left_hip": 53.3,

#   "right_hip-right_knee": 41.3,
#   "right_knee-right_ankle": 43.9,
#   "left_hip-left_knee": 41.3,
#   "left_knee-left_ankle": 43.9,

#   "left_hip-right_hip": 20,
# }

if __name__ == "__main__":

    # For running MMPose with software calculated depth
    MMPoseVideo(video_path="Tests/Short.mp4", 
                user_measurements=user_measurements, 
                baseline_measurement="left_hip-right_hip")

    # For running Deep Anything V2 MDE
    # MMPoseVideo_Deep_Anything(video_path="Tests/Short.mp4", 
    #                                 user_measurements=user_measurements, 
    #                                 baseline_measurement="left_hip-right_hip")

    # Needed for ZoeDepth MDE to run
    # torch.hub.help("intel-isl/MiDaS", "DPT_BEiT_L_384", force_reload=True)  # Triggers fresh download of MiDaS repo
    # repo = "isl-org/ZoeDepth"
    # # Zoe_N
    # model_zoe_n = torch.hub.load(repo, "ZoeD_N", pretrained=True)

    # # Zoe_K
    # model_zoe_k = torch.hub.load(repo, "ZoeD_K", pretrained=True)

    # # Zoe_NK
    # model_zoe_nk = torch.hub.load(repo, "ZoeD_NK", pretrained=True)


    # For running ZoeDepth MDE
    # MMPoseVideo_ZoeDepth(video_path="Tests/Short.mp4", 
    #                                 user_measurements=user_measurements, 
    #                                 baseline_measurement="left_hip-right_hip")