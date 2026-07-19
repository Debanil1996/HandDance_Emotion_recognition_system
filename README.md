# Dance Emotion Detection Using Computer Vision and Deep Learning

## Project Title
**Dance Emotion Detection Using Camera-Based Human Pose and Hand Movement Analysis**

---

# 1. Introduction

Dance is one of the earliest forms of human expression where movements, postures, gestures, expressions, and other elements are used to portray a person's feelings and mood. As contrasted with talking through words, dance uses expressions without words to show feelings, which adds difficulties to a machine's ability to recognize different emotions automatically.

Due to the recent improvements in different Computer Vision areas, especially through the better identification of posture and movements of a person in frames of a video, it becomes possible for machines to detect the human moves. If we put together body pose detection, hand motion detection, and time sequence model, we are able to detect emotions displayed by a dancer in a dance session.
This paper suggests an automated Dancing Emotion Detection method which uses a webcam to get live footage of the dancer, identifies landmarks on her/his body and hands, studies the dance dynamics, and guesses the emotion.


---

# 2. Problem Statement

Traditional emotion recognition focuses mainly on facial expressions and speech. However, dancers intentionally express emotions using their entire body.

The objective is to build a system capable of recognizing emotions from dance performances by analyzing:

- Full body pose
- Hand gestures
- Motion trajectories
- Movement speed
- Body orientation
- Temporal movement sequences

using computer vision and deep learning techniques.

---

# 3. Objectives

The primary objectives are:

- Detect the dancer from a live camera.
- Track body landmarks.
- Detect both hands.
- Extract skeletal features.
- Analyze temporal movement.
- Recognize emotional categories.
- Display detected emotion in real time.

---

# 4. Emotion Categories

Example emotions:

| Emotion | Dance Characteristics |
|----------|-----------------------|
| Happy | Fast energetic movements |
| Sad | Slow, downward posture |
| Angry | Sharp aggressive motions |
| Fear | Uncertain backward movement |
| Surprise | Sudden large movements |
| Calm | Smooth flowing movements |
| Excited | High energy jumps |
| Neutral | Normal practice movement |

---

# 5. System Architecture

```
Camera
   │
   ▼
Video Capture
   │
   ▼
Pose Detection
(MediaPipe / OpenPose)
   │
   ▼
Hand Detection
(MediaPipe Hands)
   │
   ▼
Feature Extraction
   │
   ▼
Sequence Generation
   │
   ▼
Deep Learning Model
(LSTM / Transformer)
   │
   ▼
Emotion Prediction
   │
   ▼
Display Result
```

---

# 6. Technologies

## Programming

- Python

## Computer Vision

- OpenCV

## Pose Detection

- MediaPipe Pose
- MediaPipe Hands

Alternative:

- OpenPose
- MoveNet
- YOLO Pose

## Deep Learning

- TensorFlow
or
- PyTorch

## Visualization

- Matplotlib
- NumPy
- Pandas

---

# 7. Feature Extraction

The model will extract:

### Body Features

- 33 pose landmarks
- Joint angles
- Shoulder width
- Hip orientation
- Spine angle
- Head direction

### Hand Features

- 21 landmarks per hand
- Finger angles
- Hand openness
- Gesture dynamics

### Motion Features

- Velocity
- Acceleration
- Movement direction
- Trajectory
- Angular velocity

### Spatial Features

- Relative joint distances
- Symmetry
- Limb orientation

---

# 8. Dataset

Possible datasets:

## EMOTIC

Contains emotional body expressions.

---

## BoLD Dataset

Body Language Dataset

Contains:

- Human body posture
- Emotion labels

---

## AIST Dance Dataset

Contains:

- Dance videos
- Multiple dance styles
- Human pose annotations

---

## Google MediaPipe Generated Dataset

Create your own dataset by recording dance videos and extracting landmarks.

---

## Kaggle Datasets

Possible search keywords:

- Dance Emotion Dataset
- Human Pose Dataset
- Dance Videos
- Human Action Recognition
- Body Language Dataset
- Emotion Recognition Dataset

---

# 9. Data Preprocessing

Steps:

1. Capture video
2. Detect person
3. Extract landmarks
4. Normalize coordinates
5. Remove missing values
6. Generate sequences
7. Label emotion
8. Save as CSV

Example:

```
Frame 1

x1,y1,z1
x2,y2,z2
...
x33,y33,z33

Hand landmarks

x1,y1,z1
...
x21,y21,z21
```

---

# 10. Feature Vector

For every frame:

Body:

```
33 landmarks × 4 values
```

Hand:

```
21 × 2 hands
```

Additional:

- Speed
- Acceleration
- Angles
- Distance

Example:

```
Frame Feature

[Pose]
[Left Hand]
[Right Hand]
[Velocity]
[Acceleration]
```

---

# 11. Deep Learning Model

Possible models:

## LSTM

Best for sequential movement.

Input

```
Sequence of landmarks
```

↓

LSTM

↓

Dense Layer

↓

Softmax

↓

Emotion

---

## GRU

Smaller and faster.

---

## Transformer

Captures long-range temporal dependencies.

---

## CNN + LSTM

CNN extracts spatial features.

LSTM analyzes movement over time.

---

# 12. Training Process

```
Video

↓

Frames

↓

Pose Detection

↓

Feature Extraction

↓

Sequence Dataset

↓

Training

↓

Validation

↓

Testing

↓

Saved Model
```

---

# 13. Real-Time Prediction

```
Camera

↓

Pose Detection

↓

Hand Detection

↓

Feature Extraction

↓

Sequence Buffer

↓

Model Prediction

↓

Emotion

↓

Display
```

---

# 14. Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

---

# 15. Challenges

- Occlusion
- Fast dance movement
- Motion blur
- Different dance styles
- Lighting changes
- Multiple dancers
- Similar body movements for different emotions
- Dataset imbalance

---

# 16. Future Improvements

- Facial expression fusion
- Voice emotion fusion
- Music emotion analysis
- 3D pose estimation
- Transformer-based emotion recognition
- Graph Neural Networks (GCN)
- Multimodal emotion recognition
- Personalized emotion adaptation

---

# 17. Expected Outcome

The final system should:

- Detect a dancer from a webcam.
- Track body and hand landmarks.
- Analyze movement over time.
- Predict the expressed emotion in real time.
- Display the predicted emotion with confidence scores.
- Be scalable to multiple dance styles and performers.

---

# 18. Folder Structure

```
HandDance_Emotion_Recognition_Detection/
│
├── README.md
├── requirements.txt
├── environment.yml
├── .gitignore
├── LICENSE
│
├── configs/
│   ├── config.yaml
│   ├── training.yaml
│   └── inference.yaml
│
├── datasets/
│   ├── raw/
│   ├── processed/
│   ├── landmarks/
│   ├── features/
│   └── labels/
│
├── notebooks/
│   ├── Dataset_Exploration.ipynb
│   ├── Feature_Visualization.ipynb
│   └── Model_Testing.ipynb
│
├── src/
│   │
│   ├── data/
│   │   ├── download_dataset.py
│   │   ├── preprocess.py
│   │   ├── create_sequences.py
│   │   └── dataloader.py
│   │
│   ├── pose/
│   │   ├── pose_detector.py
│   │   ├── hand_detector.py
│   │   ├── holistic_detector.py
│   │   └── visualization.py
│   │
│   ├── features/
│   │   ├── joint_angles.py
│   │   ├── velocity.py
│   │   ├── acceleration.py
│   │   ├── symmetry.py
│   │   └── feature_vector.py
│   │
│   ├── models/
│   │   ├── lstm.py
│   │   ├── gru.py
│   │   ├── transformer.py
│   │   ├── cnn_lstm.py
│   │   └── model_factory.py
│   │
│   ├── training/
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   ├── metrics.py
│   │   └── losses.py
│   │
│   ├── realtime/
│   │   ├── webcam.py
│   │   ├── predictor.py
│   │   └── fps_counter.py
│   │
│   ├── utils/
│   │   ├── logger.py
│   │   ├── helpers.py
│   │   ├── seed.py
│   │   └── visualization.py
│   │
│   └── main.py
│
├── checkpoints/
│
├── outputs/
│   ├── plots/
│   ├── predictions/
│   ├── confusion_matrix/
│   └── videos/
│
├── reports/
│   ├── literature_review.md
│   ├── weekly_logs/
│   ├── experiments/
│   └── final_report.md
│
└── tests/
    ├── test_pose.py
    ├── test_dataset.py
    └── test_model.py
```

---

# 19. Workflow Summary

```
Dance Video
      │
      ▼
Pose Detection
      │
      ▼
Hand Detection
      │
      ▼
Feature Extraction
      │
      ▼
Temporal Sequence Creation
      │
      ▼
LSTM / Transformer Model
      │
      ▼
Emotion Classification
      │
      ▼
Real-Time Emotion Display
```

---

# 20. Conclusion

Dance Emotion Detection combines computer vision, pose estimation, hand tracking, and deep learning to read emotional expression through movement. Utilizing body and hand landmarks in conjunction with time-based sequence models like LSTMs or Transformers, the technology is able to detect the emotions conveyed in a dance performance as the dance happens. Besides entertainment, this kind of technology can be very helpful for performance analysis, healthcare and education, human-computer interaction, and smart robotics.
