# Particle Filter Tracker

A C++ single-object video tracker that uses a particle filter driven by optical flow to follow a target across frames. The system initializes tracking with OpenCV's HOG-based person detector and then maintains the track using either dense (Dual TV-L1) or sparse (Lucas-Kanade) optical flow as the measurement model. Particles are predicted with Gaussian noise, weighted by their proximity to the flow-derived measurement, and resampled each frame to keep the estimate centered on the target. Built with CMake and requires OpenCV.
