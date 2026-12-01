from MoveNet.MoveNet import MoveNet

class MyVideoProcessor:
    def __init__(self):
        self.pose_estimator = MoveNet()

    def create_video(self, input_path):
        self.pose_estimator.run(input_path)
        print(self.pose_estimator.rep_count)


if __name__ == "__main__":
  processor = MyVideoProcessor()
  processor.create_video("MoveNet/chest-bench.gif")