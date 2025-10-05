# 🛣️ Self-Driving Car Simulator

# Autonomous Driving with Deep Learning 🚗

This project implements an **end-to-end Convolutional Neural Network (CNN)** that predicts steering angles directly from road images, inspired by **NVIDIA’s PilotNet architecture**. I built and tested it using the **Udacity Self-Driving Car Simulator**.

![Simulator](https://github.com/udacity/self-driving-car-sim/raw/master/sim_image.png "Udacity Self-Driving Car Simulator")

---

## Supervised Learning 🧠

The model uses behavioral cloning to learn human driving behavior from images captured by center, left, and right cameras. The training process includes advanced **data augmentation** (flips, shifts, brightness/shadow changes) to improve generalization.

![Training Pipeline](https://devblogs.nvidia.com/parallelforall/wp-content/uploads/2016/08/training.png "Training Pipeline")

---

## Key Highlights ✨

- **End-to-End CNN:** Predicts steering angles directly from road images  
- **Behavioral Cloning:** Learns from real human driving data  
- **Real-Time Driving:** Communicates with the simulator via Socket.IO  
- **Data Augmentation:** Random flips, shifts, shadows, and brightness adjustments  
- **Robust Performance:** Smooth, human-like driving on new and unseen tracks  

---

## Architecture 🏗️

- **Input:** 66×200 RGB (YUV) images  
- **Convolutional Layers:** 5 layers with ReLU activations  
- **Fully Connected Layers:** 3 layers for steering angle prediction  
- **Loss & Optimizer:** Mean Squared Error (MSE) with Adam optimizer  
- **Training:** ~36 epochs with early stopping to prevent overfitting  

---

## Tech Stack 🛠️

- **Languages & Libraries:** Python, Keras (TensorFlow backend), NumPy, OpenCV  
- **Tools:** Jupyter Notebook, Flask, Socket.IO  
- **Simulator:** Udacity Self-Driving Car Simulator  

---



