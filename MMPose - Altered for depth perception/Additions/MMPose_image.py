
from mmpose.apis import MMPoseInferencer

inferencer = MMPoseInferencer(
  pose2d='human',
  det_model='whole_image',
  device='cpu'
)

print("Model initialised successfully!")

image_path = 'test_image.jpg'

result_generator = inferencer(
  image_path,
  show=True,
  pred_out_dir='predictions'
)

result = next(result_generator)

print("\nPose estimation completed!")
print(result['predictions'])
