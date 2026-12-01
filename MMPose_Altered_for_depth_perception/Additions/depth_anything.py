from .libs.Depth_Anything_V2.depth_anything_v2.dpt import DepthAnythingV2
import matplotlib.pyplot as plt
import torch

class DepthAnythingV2Wrapper:
    def __init__(self):
        self.model = DepthAnythingV2(encoder='vits', features=64, out_channels=[48, 96, 192, 384])
        self.model.load_state_dict(torch.load('checkpoints/depth_anything_v2_vits.pth', map_location='cpu'))
        self.model.eval()

        self.previous_depth_map = None  # Store the previous depth map for comparison

    def infer_image(self, image):
        depth = self.model.infer_image(image)
        self.previous_depth_map = depth
        return depth

    def show_image(self, depth_map):
        plt.figure(figsize=(10, 6))
        plt.imshow(depth_map, cmap='inferno')
        plt.colorbar(label='Relative depth')
        plt.title('Depth Anything V2 Depth Map')
        plt.axis('off')
        plt.show()
