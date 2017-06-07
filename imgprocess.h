#pragma once
#ifndef IMGPROCESS_H
#define IMGPROCESS_H

#include <limits.h>
#include <array>
#include <streambuf>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <string>
#include <map>
#include <random>
#include <cmath>
#include <vector>

#include <opencv2/opencv.hpp>
#include <opencv2/core.hpp>
#include <opencv2/core/utility.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/video.hpp>
#include <opencv2/cudaoptflow.hpp>
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/cudaarithm.hpp>
#include <opencv2/cudafilters.hpp>

using namespace std;
using namespace cv;
using namespace cv::cuda;
using namespace cv::ml;


class PFilter
{
public:
    const char *PATH_ON_DISK;
    const char *FS_INPUT_VID_FILE;
    bool USE_DENSE;
    bool DISPLAY_PARTICLES;
    int TRACK_RECT_DIM;
    Point2f ObjPosition;
    float MOTION_STD_DEV;
    int MAX_PARTICLES;
    int SLEEP_BTWN_FRAMES;
    Point3f* Particles; //position (x,y) and z is the weight of the particle
    PFilter();
    ~PFilter();
    Rect GetInitialHOGTrackingRect(Mat &trackFrame);
    Rect GetTrackingRectFromUpdatedObjPosition(Mat &trackFrame);
    void InitializeParticlesAndObjPosition(Rect trackingRect);
    void ForwardPredictParticles();
    Point2f MeasuredPosition(int framenum,Mat &trackFrame,Rect trackingRect);
    float WeighParticlesByMeasuredPosition(Point2f measuredPos);
    void ResampleParticlesByWeight(float weightsum);
    Point2f UpdateObjPositionFromHeavyParticles();
    int Run(void);
private:
    Mat mframe,mdisplayframe;
    Mat mgray,mprev,mdiff,mdiffprev;
    Mat crop_mgray,crop_mprev,crop_mdiff,crop_mdiffprev;
    Mat compositeFlow;
    vector<Point2f> flowPoints[2];
    Ptr<cv::DenseOpticalFlow> dof;
    void FixTrackRectangleBounds(Mat &mframe,Rect &trackingRect);
    Point2f GetSparseFlowPoint(Rect trackingRect,vector<Point2f> &trackedPoints);
    Point2f GetDenseFlowPoint (Rect trackingRect,Mat &compositeFlow);
    int FindHeaviestParticle();
};

#endif // IMGPROCESS_H

