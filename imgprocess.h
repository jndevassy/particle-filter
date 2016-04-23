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
#include "TSegment.h"

using namespace std;
using namespace cv;
using namespace cv::gpu;

class PFilter
{
public:
    const char *PATH_ON_DISK;
    const char *FS_INPUT_VID_FILE;
    bool PRETRAINED_SEGMENT_CLASSFR;
    int FGND_CLASSFR_THRESH;
    int TRACK_RECT_DIM;
    Point2f ObjPosition;
    float MOTION_STD_DEV;
    int MAX_PARTICLES;
    int SLEEP_BTWN_FRAMES;
    Point3f* Particles; //position (x,y) and z is the weight of the particle
    PFilter();
    ~PFilter();
    void TrainSegmentationClassifier(const string &pathOnDisk,Mat &calibframe);
    Rect GetInitialHOGTrackingRect(Mat &trackFrame);
    Rect GetTrackingRectFromUpdatedObjPosition(Mat &trackFrame);
    void InitializeParticlesAndObjPosition(Rect trackingRect);
    void ForwardPredictParticles();
    Point2f MeasuredPosition(Mat &trackFrame,Rect trackingRect);
    float WeighParticlesByMeasuredPosition(Point2f measuredPos);
    void ResampleParticlesByWeight(float weightsum);
    Point2f UpdateObjPositionFromHeavyParticles();
    int Run(void);
private:
    Mat mframe,mdisplayframe;
    GpuMat gframe,ggray,gprev,gdiff,gdiffprev,gbuf1,gbuf2,gflowU,gflowV;
    gpu::PyrLKOpticalFlow pyrlk;
    TSegment *pckcf;
    void FixTrackRectangleBounds(Mat &mframe,Rect &trackingRect);
    Point2f GetForegroundCenterOfMass(Rect trackingRect,Mat &ForeMask);
    Point2f GetMaxFlowPoint(Rect trackingRect,GpuMat& gflowU,GpuMat& gflowV);
    Point2f GetAvgForegroundFlowPoint(Rect trackingRect,Mat &ForeMask,GpuMat& gflowU,GpuMat& gflowV);
    int FindHeaviestParticle();
};

#endif // IMGPROCESS_H

