# Capstone Proposal: Cairo Junction Vehicle Counter & Classifier

**Course:** CSE381 / CSE5635 Computer Vision · **Catalog brief #16 (Tier 3)** · **Student:** Youssef

## 1. Problem
Traffic planning needs to know how many vehicles pass a junction and of which type, and counting by hand is slow. I want to count cars, buses, trucks and motorcycles that cross a line in video from one fixed camera.

## 2. Pipeline
1. MOG2 background subtraction, with shadows removed
2. Morphology to clean the mask and join the parts of one vehicle
3. Track each vehicle by its centre from frame to frame
4. Classify the vehicle crops with MobileNetV3-Small, using a majority vote over several frames
5. Count each vehicle once, when it crosses the line

## 3. Data
- **My own footage:** 5–10 minutes of a junction from a fixed, high spot.
- **Labelled crops:** a few hundred, cut from that footage with the scripts in the project.
- **Synthetic clip:** 12 vehicles with a known answer, to check the code.

## 4. Difficulty
Tier 3.
- **Done already:** detection, tracking, counting, speed, and the labelling and training scripts. On the synthetic clip all 12 vehicles are counted and named correctly, using simple size rules in place of the CNN.
- **Next:** record the junction, label the crops and train the CNN.
- **Last:** compare with a manual count, then the report and demo.

## 5. Best as
A capstone. It is a complete video system for a real Cairo problem.

## 6. Stretch goal
Speed of each vehicle, from a homography between the image and the road. The code is written. It needs four road points of known size, and its accuracy has not been measured.

## Evaluation
- Counting error per class against a manual count.
- Classifier accuracy and confusion matrix on held-out crops.
- Missed and double-counted vehicles, especially when they overlap.
