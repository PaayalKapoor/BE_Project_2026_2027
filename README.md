# BE Capstone Project

## Project Title
Fitonexa - The Smart Fitness Expert
---

## Project Proposal Video
[![Fitonexa-Proposal_Video](https://img.youtube.com/vi/cta8rCHdUBc/maxresdefault.jpg)](https://www.youtube.com/watch?v=cta8rCHdUBc)

## Team Details

| Sr. No. | Name of Student | Roll No. | Branch | Email ID |
|---|---|---|---|---|
| 1 | Paayal Kapoor | 07 | AURO | 2023.paayal.kapoor@ves.ac.in |
| 2 | Yash Patil | 21 | AURO | 2023.yash.patil@ves.ac.in |
| 3 | Sayalee Mahagaonkar | 56 | AURO | 2023.sayalee.mahagaonkar@ves.ac.in |
| 4 | Gauri Jaitapkar | 47 | AURO | 2023.gauri.jaitapkar@ves.ac.in |

---

## Guide Details

**Project Guide:** Dr. Sangeetha Prasanna Ram
**Department:** Automation and Robotics  
**Institute:** VESIT, Mumbai  

---
## Demonstration & Viva
<table width="100%" style="border-collapse: collapse; border: none;">
  <tr>
    <!-- Left Image and Caption -->
    <td align="left" style="border: none; width: 50%;">
      <img src="images/review.jpeg" alt="Rath-1" width="300"><br>
      <small>Review</small>
    </td>
    <!-- Right Image and Caption -->
    <td align="right" style="border: none; width: 50%;">
      <img src="images/fitonexa.jpeg" alt="Rath-2" width="300"><br>
      <small>Hardware</small>
    </td>
  </tr>
</table>

--- 

## Review Photos
<table width="100%" style="border-collapse: collapse; border: none;">
  <tr>
    <!-- Left Image and Caption -->
    <td align="left" style="border: none; width: 50%;">
      <img src="images/review2_1.jpg" alt="Rath-1" width="300" height="300"><br>
      <small>Review</small>
    </td>
    <!-- Right Image and Caption -->
    <td align="right" style="border: none; width: 50%;">
      <img src="images/review2_2.jpg" alt="Rath-2" width="300" height="300"><br>
      <small>Hardware</small>
    </td>
  </tr>
</table>

--- 

## Final Review and Demonstration
[![Final Demonstration](https://img.youtube.com/vi/kLX11kzo5aU/hqdefault.jpg)](https://youtu.be/kLX11kzo5aU)

 

## Problem Statement

The aim of this project is to design and develop a system that solves the problem of manual and subjective assessment of physiotherapy exercises by automatically analyzing patient movement patterns using computer vision and pose estimation technology.

---

## Abstract

Physiotherapy exercises play a critical role in rehabilitation and recovery, but studies and clinical observations show that a large number of patients frequently perform prescribed exercises incorrectly when unsupervised. Incorrect posture, reduced range of motion, improper joint alignment, and inaccurate repetition execution can significantly reduce the effectiveness of rehabilitation and may even lead to delayed recovery or further injury. Continuous monitoring by physiotherapists is often impractical, creating the need for an automated and objective assessment system. 

This project proposes the development of an intelligent video-based rehabilitation monitoring system capable of analyzing patient exercise performance automatically. The system uses computer vision and pose estimation techniques to detect body landmarks from recorded exercise videos, extract key joint coordinates, calculate biomechanical angles, identify exercise repetitions, and segment movement into distinct motion phases for detailed analysis.
The implementation utilizes Python along with MediaPipe pose estimation, OpenCV for video processing, signal smoothing filters, and data analysis libraries such as NumPy and Pandas. The expected outcome is a system capable of accurately evaluating exercise quality, detecting movement deviations, and generating quantitative performance metrics. This system can be applied in physiotherapy clinics, home-based rehabilitation, tele-rehabilitation platforms, and remote patient monitoring systems.

---

## Objectives

1) To develop an indigenous physiotherapy assistance device that helps reduce the dependency on continuous in-person supervision by physiotherapists while enabling patients to safely perform rehabilitation exercises at home. 
2) To design and implement a computer vision–based motion analysis system capable of tracking patient movements in real time, extracting biomechanical features from key joints, specifically the knee joint and shoulder joint, across six commonly prescribed rehabilitation exercises.
3) To build an intelligent machine learning model that utilizes extracted joint angles and movement features to classify exercise execution as correct or incorrect and identify deviations in patient posture or movement patterns.
4) To provide real-time corrective feedback to patients by detecting improper exercise execution and suggesting movement corrections in order to reduce recovery time, prevent the risk of secondary injury, and improve rehabilitation effectiveness.
5) To validate the performance and clinical applicability of the device through pilot studies conducted in collaboration with three physiotherapy clinics, using expert-labelled exercise data provided by professional physiotherapists, and to document the findings through research publication.

---

## Scope of the Project

- Design and development of a prototype rehabilitation assistance device that can be mounted in front of the patient and capture exercise movements in real time.
- Development of a computer vision–based pose estimation system for detecting and tracking body landmarks during rehabilitation exercises using video input.
- Implementation of a biomechanical motion analysis pipeline to extract joint coordinates and calculate movement-based features such as joint angles for the knee and shoulder joints.
- Development of a machine learning model trained on extracted movement features to classify exercise performance as correct or incorrect based on expert-labelled physiotherapy data.
- Integration of a real-time feedback mechanism capable of identifying incorrect exercise execution and suggesting corrective actions to prevent further injury and improve recovery outcomes.
- Coverage of six rehabilitation exercises focusing on two major joints: the knee joint and shoulder joint.
- Data collection, pilot testing, and performance validation through clinical studies conducted across three physiotherapy clinics in collaboration with professional physiotherapists.
- Documentation of results and publication of research findings in the form of at least one research paper.
  
---

## Existing System

Phoenix by Sword Health
Sword Health introduced Phoenix, an AI Care Specialist that guides and reacts to members during their sessions through natural conversation, bringing the clinical experience and expertise of a clinician to wherever the patient is. Sword patients join sessions using a tablet from the company that can track their movement. Phoenix monitors their progress, and after each session summarises their performance data and sends it to one of Sword's human clinicians for review.
While Phoenix represents a significant step in AI-assisted rehabilitation, it carries several notable limitations. Its solutions, designed for employers and health plans, include tablets and wearable motion sensors — meaning the system requires proprietary hardware provided by Sword Health rather than a standard camera, making it inaccessible to smaller clinics or patients without corporate health coverage. Phoenix is available to over 10,000 employers across three continents, positioning it as an enterprise product rather than a clinic-level or individual patient tool. It is designed for general musculoskeletal conditions and does not address condition-specific rehabilitation such as the exercise protocols prescribed for slip disc patients. Additionally, the system still routes all AI recommendations through human clinicians for approval, meaning it cannot operate as a fully autonomous monitoring system.

Smart Mirrors
Smart mirrors are large display systems equipped with cameras and pose estimation software, typically mounted in a fixed location such as a clinic room or home gym. They overlay real-time skeletal tracking on the patient's reflection and provide visual or audio feedback on exercise form.
The core limitations of smart mirrors are accessibility and cost. The hardware itself is expensive to manufacture and install, making widespread deployment across physiotherapy clinics impractical. Because the mirror must be mounted in a fixed location, it cannot be used in a home setting without significant infrastructure. The systems are also designed primarily for upright exercises and general fitness movements, and have not been validated for supine rehabilitation exercises such as those prescribed for spinal conditions. Furthermore, most smart mirror systems rely on rule-based thresholds for feedback rather than patient-specific adaptive models, meaning they cannot account for the individual range of motion limitations common in clinical rehabilitation populations.

Fitness and Exercise Tracking Applications
Apps such as MyLift represent the consumer end of AI-assisted exercise monitoring. MyLift AI is a fitness coaching application that uses artificial intelligence to provide personalised workout guidance, exercise tracking and training recommendations. However, the AI coach is intended for general fitness guidance only — it is not a medical service, and the advice provided does not constitute professional medical, physiotherapy or dietetic advice. 
This distinction is fundamental. Consumer fitness applications are designed for healthy individuals performing gym exercises such as squats, deadlifts and bench press. They are not built for clinical populations with restricted range of motion, specific prescribed exercise protocols or conditions requiring careful monitoring of compensatory movements. They provide no mechanism for a physiotherapist to review session data, set patient-specific target ranges, or receive alerts when a patient performs an exercise incorrectly. The feedback these apps provide is generic rather than condition-specific, and none of them address supine rehabilitation exercises relevant to spinal conditions.

None of the existing systems combine condition-specific exercise monitoring, patient-specific adaptive feedback, edge-based real-time inference, and clinical accessibility in a single deployable device. Fitonexa addresses this gap by building a low-cost camera-based system using pose estimation and per-exercise machine learning classifiers that can be deployed directly in a physiotherapy clinic without proprietary hardware, enterprise contracts or internet dependency - while providing real-time, rep-level feedback calibrated to each patient's prescribed range of motion. 

---

## Proposed System

The proposed solution is the development of a low-cost intelligent physiotherapy assistance device capable of monitoring rehabilitation exercises in real time and providing corrective feedback to patients performing exercises at home. The system is designed to function as an assistive extension of the physiotherapist, allowing patients to continue rehabilitation outside clinical settings while reducing the risk of improper exercise execution, secondary injury, and delayed recovery.
The system works by capturing real-time video frames of the patient using an onboard camera. For each frame, body landmarks corresponding to the key joints required for a specific rehabilitation exercise are detected using the MediaPipe pose estimation model. Using the extracted joint coordinates, exercise-specific biomechanical angles are calculated using the three-point angle formula. The angle undergoing the highest range of motion is selected as the tracking angle, and rep detection logic is applied by identifying peaks or valleys in the movement data depending on the exercise being performed. Rep boundaries are then established, allowing individual exercise repetitions to be isolated for further analysis.
Each repetition is further segmented into multiple movement states representing different phases of exercise execution. Statistical features including mean, minimum, maximum, range, and standard deviation are computed for each state, creating the feature set used to build the training dataset. This data preparation pipeline enables detailed movement analysis while ensuring that error identification is specific to individual phases of an exercise.
The prepared dataset is then used to train multiple machine learning models, including Random Forest and Long Short-Term Memory (LSTM) networks, in order to determine the model that provides the highest classification accuracy. The best-performing model will subsequently be deployed on edge hardware for real-time inference and patient feedback. System performance and clinical applicability will be validated through pilot studies conducted across three physiotherapy clinics.
The major hardware components used in the system include an NVIDIA Jetson Nano 4GB Developer Kit for edge processing, a Logitech C922 Pro HD camera for video capture, a 7-inch HDMI display for user interaction and feedback visualization, a 64GB SD card for storage, and a 20,000 mAh battery pack for portable operation.
The expected outcome is an affordable and portable rehabilitation monitoring system capable of assisting physiotherapists by enabling accurate home-based exercise monitoring, reducing clinician workload, improving patient compliance, shortening recovery time, and preventing injuries caused by incorrect exercise execution.

---

## System Architecture

![System Architecture](images/System_Architecture.png)

---

## Hardware Requirements

![Hardware Requirements](images/Hardware.png)

---

## Software Requirements

![Software Requirements](images/Software.png)

---

## Technologies Used

1) Python – Core programming language for backend development and ML pipeline.
2) NVIDIA Jetson Nano / Jetson Orin – Edge device for real-time on-device inference.
3) Computer Vision – Real-time analysis of patient movement through video input.
4) MediaPipe – Pose estimation and body landmark detection.
5) OpenCV – Video capture and frame-by-frame image processing.
6) Signal Processing – Noise reduction and smoothing of joint angle data.
7) Machine Learning – Classification of exercise performance as correct or incorrect.
8) Edge AI Deployment – Running trained ML models locally on embedded hardware.
9) Embedded Systems – Integration of camera, display, battery, and feedback modules.
10) Cloud Database – Storage and transmission of patient exercise session data.
11) Mobile/Web Application – Interface for physiotherapists to monitor patient progress.
12) Haptic and Audio Feedback – Real-time corrective feedback for patients during exercise.

---

## Methodology

1. Literature Survey
Research existing rehabilitation technologies, exercise monitoring systems, computer vision approaches, and currently available physiotherapy assistance solutions such as smart mirrors, rehabilitation platforms, and AI-based movement analysis systems.
2. Problem Identification
Identify the challenges in home-based physiotherapy rehabilitation, including incorrect exercise execution, lack of continuous physiotherapist supervision, high cost of existing solutions, and increased risk of delayed recovery or further injury.
3. Requirement Analysis
Determine the system requirements including supported rehabilitation exercises, key joints to be monitored (knee and shoulder), hardware components, camera specifications, real-time feedback mechanisms, machine learning requirements, and clinical validation needs.
4. System Design
Design the complete hardware and software architecture including edge device integration, camera setup, pose estimation pipeline, feature extraction workflow, machine learning inference system, feedback mechanisms, and physiotherapist monitoring interface.
5. Hardware / Software Development
Develop the embedded hardware prototype using the edge computing device and implement the software pipeline for pose estimation, joint angle calculation, repetition detection, state segmentation, feature extraction, and machine learning model development.
6. Integration
Integrate all system components including camera input, pose estimation model, machine learning inference pipeline, display unit, speaker system, haptic feedback module, cloud database, and physiotherapist application interface.
7. Testing and Validation
Train and evaluate machine learning models using collected exercise data, deploy the best-performing model on the edge device, and conduct pilot clinical validation studies at three physiotherapy clinics to evaluate system accuracy and usability.
8. Documentation and Publication
Document system architecture, implementation methodology, experimental results, and clinical validation outcomes, followed by preparation of research publication based on project findings.

---

## Project Timeline
| Week | Task Planned | Status |
|---|---|---|
| **1. Supine Heel Slides – Model V1** | Train the first ML model using the finalized supine heel-slide dataset | **16 August 2026** |
| **2. Model Improvement & Validation** | Evaluate performance and iteratively improve the model using feature engineering, PCA and other optimization techniques | **August–September 2026** |
| **3. Continued Data Collection** | Expand the patient dataset and pursue hospital collaborations for larger and more diverse clinical data | **Ongoing** |
| **4. Shoulder Flexion Model** | Develop and train the model for shoulder flexion; target **≥75–80% accuracy** | **Mid-October 2026** |
| **5. Gym Exercise Dataset** | Shortlist and begin data collection for **2–3 gym-based exercises** | **September–October 2026** |
| **6. Edge Deployment** | Deploy the trained model and processing pipeline on **Jetson Orin**, subject to hardware availability | **1st Week of November 2026** |

---

## Weekly Progress Updates
| Week | Date | Work Completed | Work Planned for Next Week | Issues / Challenges | Github Commit Link |
|---|---|---|---|---|---|
| **Week 1** | **03/08/26 – 09/08/26** | • Dataset labelling and validation<br>• Added S2/S4 duration features for velocity detection<br>• Started processing RealSense `.db3` data<br>• Jetson Nano setup with OpenCV & MediaPipe<br>• Continued patient data collection | • Resolve contradictory heel-lift features<br>• Improve heel-lift detection<br>• Prepare dataset for ML training | • Landmark jitter and low visibility<br>• Contradictory heel-lift values | **[View Commit](https://github.com/PaayalKapoor/BE_Project_2026_2027/commit/f693c846badc1ecb4ae3e08d7e8719a98a638617#diff-a90ef417cae581793383f154a9dfa72162299f470c75ab8972c8f5a20bdbde23)**  |
| **Week 2** | **10/08/26 – 15/08/26** | • Tested multiple heel-lift detection approaches<br>• Trained first Random Forest model: **82% accuracy**<br>• Identified torso normalization as source of contradictions<br>• Revised heel-lift baseline/range calculations<br>• Regenerated dataset | • Improve model performance<br>• Collect missing patient height data<br>• Start shoulder flexion dataset generation | • Low precision/recall (~43%)<br>• Dataset imbalance and limited data<br>• Contradictory heel-lift features | **[View Commit](https://github.com/PaayalKapoor/BE_Project_2026_2027/commit/01a79ddbb0735e16fe7e482d4701b6cc2a8932ea)** |
| **Week 3** | **17/08/26 – 22/08/26** | • Developed and evaluated weighted and unweighted XGBoost training pipelines<br>• Used 5-fold validation for model evaluation<br>• Achieved an overall **F1-score of 0.67** and **Correct-class F1-score of 0.80**<br>• Continued expert annotation for Supine Heel Slides and Shoulder Flexion<br>• Gathered patient height data<br>• Evaluated Arduino Uno Q for deployment<br>• Researched depth-camera-compatible exercises and collected additional patient data | • Further improve model performance<br>• Continue height data collection and dataset refinement<br>• Shortlist exercises involving movement in the Z-plane<br>• Continue data collection for Supine Heel Slides and Shoulder Flexion | • Arduino Uno Q was unsuitable for the project as OpenCV could not be installed<br>• Model performance still requires improvement, particularly for error detection | **[View Commit](https://github.com/PaayalKapoor/BE_Project_2026_2027/commit/9726e3a85fcff68a963f547b1df825740a44c94f)** |
| **Week 4** | **24/08/26 – 29/08/26** | • Shortlisted **Bicep Curls and Squats** for depth-camera data collection and finalized filming setup<br>• Updated Supine Heel Slides pipeline with **pixels-per-cm normalization** using patient height<br>• Regenerated and cleaned the dataset; **259 repetitions** retained<br>• Trained and evaluated **Random Forest and XGBoost** models on the updated dataset<br>• Continued patient data collection for Supine Heel Slides and Shoulder Flexion | • Further improve Supine Heel Slides model performance<br>• Analyse and address speed-error classification performance<br>• Continue data collection and validation<br>• Begin recording Bicep Curls and Squats using the depth camera | • Slanted camera angles caused landmark jitter, requiring affected videos to be discarded<br>• Contradictory rows still present in the regenerated dataset<br>• Speed-error classification performance remains comparatively low | **[View Commit](https://github.com/PaayalKapoor/BE_Project_2026_2027/commit/c69cc53f2348132a6e643528be2e400211f706fd)** |
| **Week 5** | **31/08/26 – 05/09/26** | • Expanded dataset to **392 repetitions** and continued model training<br>• Tested RF, XGBoost, AdaBoost and Logistic Regression<br>• Explored binary classification for heel-lift and velocity errors<br>• Logistic Regression showed more meaningful feature weighting compared to tree-based models<br>• Set up depth camera pipeline for Bicep Curls using raw `.db3` data<br>• Studied Raspberry Pi for possible deployment<br>• Continued patient data collection and explored hospital collaboration<br>• Reviewed research paper requirements and identified changes needed in the Phase 1 rule-based system | • Further optimize the ML models and feature set<br>• Continue data collection and annotation<br>• Develop dataset for Bicep Curls and Squats<br>• Implement required changes to the Phase 1 system for research validation | • Severe class imbalance, particularly for velocity-error samples<br>• Tree-based models assigned high importance to less relevant features<br>• Velocity-error detection remains challenging<br>• Need certified expert annotations for final system accuracy evaluation | **[Model Updates](https://github.com/PaayalKapoor/BE_Project_2026_2027/commit/1e875cfc3318388ecd8950f620ad7c4bbd8833bc) [Depth Camera Integration](https://github.com/PaayalKapoor/BE_Project_2026_2027/commit/c96dcb5d4bb9330318be1364a99f6daff71f5ad7)** |
| **Week 6** | **08/09/26 – 11/09/26** | • Continued annotation of Shoulder Flexion data and generated Dataset – Approach 2<br>• Modified Phase 1 rule-based system and dataset pipeline for Squats<br>• Explored neural-network approaches for time-series classification<br>• Evaluated SVM and Logistic Regression; limited by small and imbalanced dataset<br>• Trained an LSTM model for heel-lift and velocity-error detection<br>• Continued discussions with Sushrut Hospital for data collection | • Collect additional clinical data<br>• Continue LSTM and time-series model evaluation<br>• Improve Phase 1 validation pipeline and cross-verify outputs with certified expert annotations<br>• Resume hyperparameter tuning once sufficient data is available | • Limited and highly imbalanced dataset causing unstable evaluation metrics<br>• SVM performance was lower than previous tree-based models<br>• Hyperparameter tuning deferred until more data is collected | **[SVM Model](https://github.com/PaayalKapoor/BE_Project_2026_2027/commit/4e1dd52023bba2f3c7841772e8d2de250b9015e7)<br>[LSTM Model](https://github.com/PaayalKapoor/BE_Project_2026_2027/commit/a7299c86008c41aef77a97515f72f2a6b9499138)** |
| **Week 7** | **15/09/26 – 19/09/26** | • Started development of **live feature extraction** for Supine Heel Slides<br>• Started testing **Kalman filtering** to avoid the delay caused by Savitzky–Golay filtering<br>• Recorded additional Supine Heel Slide videos from family & friends<br>• Added a **velocity feature** to improve velocity-error classification and regenerated the dataset<br>• Trained and evaluated **Logistic Regression, SVM, RF, XGBoost and AdaBoost** models<br>• Improved Shoulder Flexion feature extraction with interpolation and other important features | • Continue development of live feature extraction<br>• Evaluate Kalman filter for real-time processing<br>• Continue improving model performance using the new velocity feature<br>• Continue Shoulder Flexion dataset generation and model development | • Real-time processing requires a causal filter without future samples<br>• Velocity-error classification remains challenging due to limited positive samples<br>• Shoulder Flexion feature extraction required modifications and debugging | **[Shoulder Flexion Feature Extraction](https://github.com/PaayalKapoor/BE_Project_2026_2027/commit/47784a83f81013885e9b6733035214f22aeafe7d)<br>[Dataset Generated](https://github.com/PaayalKapoor/BE_Project_2026_2027/commit/3f9c9480b108ddec1ab2a3cbc3a5f4622ea147fb)** |
| **Week 8** | **21/09/26 – 26/09/26** | • Received permission for data collection from Sushrut Hospital<br>• Continued annotation for shoulder flexion execise through an online meet with a physiotherapist<br>• Continued data collection in clinics<br>• Interfaced web canera with Jetson Nano | • Finish development of live feature extraction<br>• Try training sequential (temporal) dataset with Encoder based models and Attention LSTM<br>• Continue Shoulder Flexion dataset generation and model development | • The sequential model learns the whole temporal pattern. But heel lift is present only in a part of the sequence and the start of that sequence is not deterinistic. This leads to lower precision for heel lift class. Correct reps are being classified as heel lift error since the model has learnt an incorrect pattern for heel lift. Thus, try training this data using Attention based LSTM which would focus on the important part of the sequence | **[Livestream Supine Heel Slides Feature Extraction & Supine Heel Slides (Temporal) Dataset Generated](https://github.com/PaayalKapoor/BE_Project_2026_2027/commit/e4e389333b0cd30a4db24cb3ef75352005490c4e)** |
| **Week 9** | **05/10/26 - 11/10/26** |  • Completed annotation of all currently available videos for shoulder flexion exercise<br>•  Continued data collection by visiting clinics<br>• Started writing the first draft for the research paper for statistical analysis approach<br>• Deployed and installed all required dependencies and libraries on Jetson Orin<br>• Started developing the pipeline for training sequential data on Encoder<br>• Started developing shoulder flexion model development code. | • Continue dataset collection<br>• Complete shoulder flexion model development<br>• Complete encoder model development<br>• Further hardware integration with Jetson Orin | • Low precision for heel lift error in the sequential data approach: Since the heel lift error is present only for some frames in the repetition, and its time of occurrence is unknown, a lot of correct reps were being identified as having heel lift. | **[Shoulder Flexion Dataset](https://github.com/PaayalKapoor/BE_Project_2026_2027/commit/58c1d3ca16d7b9f8625cf41a42943687126708f3)** | 
| **Week 10** | **12/10/26 - 18/10/26** | • Visited multiple clinics for data collection<br>• Made modifications to the shoulder flexion extraction code to include height normalization & re-generated the dataset<br>• Trained sequential data for supine heel slides using encoder<br>• Integrated RGB-D camera with Jetson Orin<br>• Achieved pose estimation using Mediapie through video data form RGB-D camera on Jetson Orin<br>• Continued working on the research paper<br>• Trained different shoulder flexion models on the height normalized dataset | • Continue data collection across clinics and start collecting data from patients at sushrut hospital<br>• Complete the 1st draft of the research paper<br>• Keep improving the Shoulder Flexion & Supine Heel Slides models respectively<br>• Start working on the development of the real time feature extraction code<br>• Develop the feature extraction code for shoulder abduction | • Realized that the shoulder flexion feature extraction pipeline consisted of normalization using torso length which provided skewed results after model training<br>• When two videos that captured the same person doing the same exercise but were recorded in 0.5x and 1x respectively, were processed - we realised that using ultra wide lenses provided very different metrics as the 1x lens. Therefore, we then started analyzing other videos that were shot in 1x and 0.5x respectively<br>• Due to a very limited dataset of only 122 rows, the metrics that were being obtained by averaging the results of the 5 folds were very skewed | **[Shoulder Flexion Trained Models](https://github.com/PaayalKapoor/BE_Project_2026_2027/commit/13bf23d615442d07170cab6bda321204f425e309)** | 
| **Week 11** | **19/10/26 - 25/10/26** | • Visited multiple clinics for data collection<br>• Retrained Shoulder Flexion Models on additional data<br>• Trained sequential data for supine heel slides using attention based LSTM<br>• Continued working on the research papers for rule based system and statistical analysis<br>• Developed feature extraction pipeline for shoulder abduction | • Continue data collection across clinics <br>• Complete the 1st draft of both the research papers<br>• Continue working on the development of the real time feature extraction code| • Attention based LSTM should perform even better on heel lift error<br> •For shoulder flexion, no such repetitions have been identified that perform only momentum based error | **[Shoulder Abduction Feature Extraction Pipeline](https://github.com/PaayalKapoor/BE_Project_2026_2027/commit/dd02b9d353d6331ed005d79be92aa5689d535ff4)** <br> **[Attention Based LSTM Training Pipeline](https://github.com/PaayalKapoor/BE_Project_2026_2027/commit/4cc868208a9faea80a93a1459e8e3b29533f1d94)**| 



---

## Design Files

Upload and link all design files here.

| File Type       | File Name / Link |          Description          |
| --------------- | ---------------- |          -----------          |
| CAD Model       |                  |                               |
| Circuit Diagram |                  |                               |
| PCB Design      |                  |                               |
| Flowchart       |  Flowchart.png   | System Architecture & Design  |
| Simulation File |                  |                               |
---

## Flowchart / Algorithm

![Flowchart](images/System_Architecture.png) 

---

### Algorithm

1) Start: The rehabilitation session begins when the patient powers on the device and initiates a therapy session.
2) Initialize the system: The edge device (Jetson Nano / Jetson Orin) initializes all hardware and software components, including the camera module, display unit, battery management system, audio feedback module, and the machine learning inference pipeline. The patient then selects the prescribed rehabilitation exercise through the device interface.
3) Read Input from Sensors/ User: The camera continuously captures real-time video frames of the patient while performing the selected exercise. These frames serve as the primary input to the system.
4) Process Data: Each captured frame is processed using the MediaPipe pose estimation model to identify exercise-specific body landmarks and joint coordinates. Using these coordinates, key biomechanical angles required for exercise assessment are calculated using the three-point angle formula. A repetition detection algorithm identifies exercise repetitions by tracking peaks or valleys in the movement of the tracking angle, depending on the exercise type. Frames belonging to each repetition are isolated and further segmented into movement states. Statistical features such as mean, minimum, maximum, range, and standard deviation are then calculated for each state to generate the feature set. These features are passed into the trained machine learning model deployed on the edge device for exercise classification.
5) Generate Output/ Feedback: The machine learning model classifies the exercise as correct or incorrect based on movement quality. If improper movement patterns are detected, the system generates corrective feedback indicating what adjustment the patient should make to prevent injury.
6) Display/ Store/ Transmit Results: Real-time feedback is delivered through visual cues on the display, audio feedback through the speaker system, and haptic feedback through the wristband. Once the exercise session is completed, session data is transmitted to the cloud database through HTTP requests. Summary reports and exercise performance data are then made available on the physiotherapist’s mobile/web application for review and monitoring of patient progress.
7) Stop: The rehabilitation session ends after the exercise routine is completed, all session data is stored successfully, and the device returns to standby mode awaiting the next session.

---

## Implementation Details

The project involves the development of an AI-powered physiotherapy rehabilitation assistance system capable of monitoring patient exercises in real time, analyzing movement quality, and providing corrective feedback. The system combines embedded hardware, computer vision, machine learning, and cloud connectivity to enable home-based rehabilitation under remote physiotherapist supervision. 

### Hardware Implementation

The hardware prototype is built around the NVIDIA Jetson Nano Developer Kit / Jetson Orin edge computing platform, which performs on-device processing and machine learning inference. A Logitech C922 Pro HD Webcam camera captures real-time video frames of the patient while performing rehabilitation exercises. A 7-inch HDMI display provides visual interaction and feedback to the patient during exercise sessions. A rechargeable 20,000 mAh battery powers the portable device, enabling standalone operation without continuous external power supply. An integrated speaker and amplifier module provides audio-based corrective feedback, while a wearable haptic wristband is included for vibration-based feedback cues. All hardware components are connected through the embedded processing board and enclosed in a portable prototype suitable for home-based rehabilitation use. 

### Software Implementation

The software system is primarily developed using Python. Real-time video frames captured by the camera are processed using MediaPipe pose estimation to identify exercise-specific body landmarks and joint coordinates. Using these coordinates, biomechanical joint angles are calculated through the three-point angle formula. A repetition detection algorithm identifies individual exercise repetitions by detecting peaks or valleys in movement data depending on exercise type. Each repetition is segmented into movement states, and statistical features such as mean, minimum, maximum, range, and standard deviation are extracted from each state. These features form the input dataset used to train machine learning models including Random Forest and LSTM networks. The best-performing model is deployed on the edge device for real-time exercise classification. Session data is transmitted to a remote database through HTTP requests and can later be reviewed by the physiotherapist through a mobile or web application. 

---

## Code Structure
```text
BE-Capstone-Project/
│
├── README.md
├── docs/
│   ├── literature_survey.md
│   ├── Heel_Slides.pdf
│   ├── Patient_Consent_Form.pdf
│   ├── PrivacyAssurance.pdf
│   ├── Q_Angle_Core_Compensation.pdf
│   ├── Shoulder_Anatomy.pdf
│   ├── Supine_Heel_Slides.pdf
│   └── IDAPT_Proposal.pdf
├── hardware/
│
├── software/
│   ├── FeatureExtraction_StatisticalAnalysis_SupineHeelSlides.py
│   └── Joint_Coordinates_Identification.py
│
├── images/
│   ├── System_architecture.png
│   ├── Hardware.png
│   ├── Software.png
│   ├── Tests.png
│   ├── Weekly_Progress.png
│   ├── Project_Timeline.png
│   └── Sample.png
│
└── references/
    └── Research_Paper_1_Ref_Goniometer.pdf
```
---

## How to Run the Project

Step 1: Set Up the Hardware
Connect all hardware components including the Jetson Nano / Jetson Orin, USB camera, HDMI display, speaker module, and power supply. Ensure the camera is positioned correctly in front of the patient.

Step 2: Install Required Dependencies
Install all required Python libraries and frameworks.
pip install mediapipe opencv-python numpy pandas scikit-learn tensorflow matplotlib. Also install the required NVIDIA JetPack SDK and Ubuntu dependencies for the Jetson device.

Step 3: Load the Pose Estimation and Machine Learning Models
Download the MediaPipe Pose Landmarker model and load the trained machine learning model used for exercise classification.
python download_model.py

Step 4: Run the Main Application
Start the rehabilitation monitoring system. The camera begins capturing real-time video frames and starts exercise analysis.
python main.py

Step 5: Perform the Prescribed Exercise
The patient stands or sits in front of the device and performs the exercise recommended by the physiotherapist. The system continuously tracks movement and analyzes exercise performance.

Step 6: Observe Output and Feedback
The system displays real-time corrective feedback on the screen and provides audio / haptic feedback whenever incorrect exercise execution is detected. Session data is stored locally and transmitted to the cloud database for physiotherapist review.

---

## Testing and Results

![Tests](images/Tests.png) 


---

## Result Images / Videos

![Result](images/Sample.png) 


---

## Applications

1) Home-based Physiotherapy Rehabilitation – Enables patients to perform rehabilitation exercises safely at home without constant in-person supervision.
2) Remote Patient Monitoring – Allows physiotherapists to track patient exercise performance and recovery progress remotely.
3) Sports Injury Rehabilitation – Assists athletes in performing recovery exercises correctly while reducing the risk of reinjury.
4) Clinical Rehabilitation Support – Can act as an assistive tool for physiotherapists in clinics to automate exercise monitoring and assessment.

---

## Advantages

1) Reduces Physiotherapist Workload – Minimizes the need for continuous manual supervision during routine rehabilitation sessions.
2) Real-Time Corrective Feedback – Provides immediate visual, audio, and haptic feedback to prevent incorrect exercise execution.
3) Portable and Low-Cost Solution – Edge-based design makes the system more affordable compared to existing commercial rehabilitation systems.
4) Improves Recovery Outcomes – Helps patients perform exercises correctly, reducing injury risk and potentially shortening recovery time.

---

## Limitations

1) Exercise-Specific Training Required – The machine learning model must be trained separately for each rehabilitation exercise.
2) Dependence on Camera Positioning – Incorrect camera angle or poor lighting may reduce pose detection accuracy.
3) Limited Exercise Coverage – The current system is designed only for selected knee and shoulder rehabilitation exercises.
4) Clinical Validation Still Required – Large-scale testing is necessary to fully validate performance in real-world clinical settings.

---

## Future Scope

1) Expand Exercise Library – Support a larger number of rehabilitation exercises across additional joints and body movements.
2) Improve Model Accuracy – Train on larger datasets and explore more advanced deep learning architectures.
3) Wearable Sensor Integration – Combine computer vision with IMU or motion sensors for improved movement analysis.
4) Tele-Rehabilitation Platform Development – Develop a complete cloud-connected platform for remote physiotherapy sessions and long-term patient monitoring.

---

## Research Paper / Publication

| Item | Details |
|------|---------|
| Paper Title | Real-Time Pose Estimation for Resource-Constrained Edge Devices |
| Conference / Journal | To be decided |
| Paper Status | In Progress |
| Expected Submission Date | December 2026 |
| Paper Link | Yet to be published |

---

## References

[1] X. A. Yue, Y. Gu, and B. Yu, “Validation of Single-Camera MediaPipe BlazePose for Knee Joint Angle Measurement: Concurrent Validity, Inter-Rater Reliability, and Exploratory Test-Retest Reliability Across Multiple Functional Tasks,” submitted to JMIR Rehabilitation and Assistive Technologies, May 26, 2026. 


[2] R. Sharma, V. Vaibhav, R. Meshram, B. Singh, and G. Khorwal,
“A Systematic Review on Quadriceps Angle in Relation to Knee Abnormalities,”
PMCID: PMC9974941, PMID: 36874732.

---

## Declaration

We declare that this project work is carried out by our team as part of the BE Capstone Project. The work will be regularly updated on GitHub and all references used will be properly cited.

---
