# Sports Video Object Detection using YOLO and OpenCV

A simple computer vision project that detects players in sports videos (cricket, football, etc.) using YOLOv8 and OpenCV. It processes the video frame by frame and draws bounding boxes around detected players.

Basically I wanted to try out YOLO for object detection and thought sports videos would be a cool use case since there's a lot of movement and multiple people to detect.

## Tech Used

- Python 3.8+
- OpenCV - for reading/writing video and drawing on frames
- NumPy
- Ultralytics YOLOv8 (pretrained on COCO dataset)

## How to Run

1. Install dependencies:
```bash
pip install opencv-python numpy ultralytics
```

2. Put your sports video in the project folder and name it `input_video.mp4` (or change the path in `main.py`)

3. Run:
```bash
python main.py
```

4. Press `q` to stop early. The output video will be saved as `output_video.avi`

> Note: The first time you run it, YOLO will automatically download the pretrained model (~6MB). You need an internet connection for that.

## How it Works

- OpenCV reads the video frame by frame using `VideoCapture`
- Each frame is passed to the YOLOv8 model which detects objects
- We filter detections to only keep "person" class (class id 0 in COCO)
- Bounding boxes are drawn on the frame with confidence scores
- Processed frames are displayed in a window and saved to output video

## Limitations

- It only detects "person" — so it can't tell apart players from referees or even audience sometimes
- Ball detection doesn't really work with this approach since the ball is too small in most frames
- Might be slow on longer videos without a GPU

## Future Improvements

- Add player tracking across frames (maybe using DeepSORT)
- Try to distinguish between teams using jersey color detection
- Add a counter showing how many players are detected per frame
- Maybe try fine-tuning the model on sports-specific dataset for better accuracy

## Sample Output

The output shows green bounding boxes around detected players with confidence scores. Works best with broadcast-quality sports footage where players are clearly visible.

---
*Built this as a learning project to understand how object detection works on video data.*
