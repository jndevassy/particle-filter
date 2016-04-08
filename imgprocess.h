#ifndef IMGPROCESS_H
#define IMGPROCESS_H

#include <iostream>
#include <iomanip>
#include <string>
#include <map>
#include <random>
#include <cmath>
#include <opencv2/opencv.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/gpu/gpu.hpp>
#include <opencv2/gpu/gpumat.hpp>
#include "opencv2/core/core.hpp"
#include "opencv2/features2d/features2d.hpp"
#include "opencv2/opencv_modules.hpp"
#include "opencv2/nonfree/gpu.hpp"

using namespace std;
using namespace cv;
using namespace cv::gpu;

class PFilter
{
public:
    const char *FS_INPUT_VID_FILE;
    float MEASR_STD_DEV;
    int TRACK_OBJ_PTS;
    int TRACK_RECT_DIM;
    Point2f ObjPosition;
    float MOTION_STD_DEV;
    int MAX_PARTICLES;
    Point3f* Particles; //position (x,y) and z is the weight of the partcile
    PFilter();
    ~PFilter();
    Rect GetInitialTrackingRect(Mat &mframe,Mat &mdisplayframe);
    Rect GetTrackingRectFromUpdatedObjPosition(Mat &mframe,Mat &mdisplayframe);
    void GetObjTrackPointsByRect(Mat &mframe,Mat &mdisplayframe,Rect trackingRect,vector<Point2f> &trkpoints);
    void InitializeParticlesAndObjPosition(vector<Point2f> &trkpoints);
    void ForwardPredictParticles();
    void MeasureNewObjPoints(vector<Point2f> &trkpoints,vector<Point2f> &nextpoints,vector<uchar> &statuspts);
    float WeighParticlesByNewObjPoints(vector<Point2f> &trkpoints,vector<Point2f> &nextpoints,vector<uchar> &statuspts);
    void ResampleParticlesByWeight(float weightsum);
    Point2f UpdateObjPositionFromHeavyParticles(Mat &mframe,Mat &mdisplayframe);
    int Run(void);
private:
    Mat mframe,mdisplayframe;
    GpuMat cropgmat,gframe,ggray,gprev,gdiff,gdiffprev,gbuf1,gbuf2;
    GpuMat gprevpts,gnextpts,gstatuspts;
    gpu::PyrLKOpticalFlow pyrlk;
    void UploadFloatGpuMat(GpuMat& gmat,vector<Point2f>& vec);
    void UploadUCharGpuMat(GpuMat& gmat,vector<uchar>& vec);
    void DownloadFloatGpuMat(const GpuMat& d_mat,vector<Point2f>& vec);
    void DownloadUCharGpuMat(const GpuMat& d_mat,vector<uchar>& vec);
    Point2f ComputeCenterOfMass(vector<Point2f> &trkpoints);
};

#endif // IMGPROCESS_H

