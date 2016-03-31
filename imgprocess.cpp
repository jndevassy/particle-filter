#include "imgprocess.h"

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

ImgProcess::ImgProcess()
{
    FS_INPUT_VID_FILE = "/home/mit/Videos/IR-Clip-Short.mov";
    gpu::setDevice(0);
}

ImgProcess::~ImgProcess()
{
}

static void copyPrintTrackedPoints(vector<uchar>& vecPtsStatus,vector<Point2f>& vecNextPts,GpuMat& gprevpts)
{
    Mat prevmat(1,gprevpts.cols,CV_32FC2);
    gprevpts.download(prevmat);
    for (size_t i = 0; i < vecPtsStatus.size(); ++i) 
        if (vecPtsStatus[i]) 
        {
            cout << "tracked[" << i << "]= " << vecNextPts[i] << endl;
            prevmat.at<Vec2f>(0,i) = vecNextPts[i];
        }
    gprevpts.upload(prevmat);    
}

static void downloadFloat(const GpuMat& d_mat, vector<Point2f>& vec)
{
    vec.resize(d_mat.cols);
    Mat mat(1, d_mat.cols, CV_32FC2, (void*)&vec[0]);
    d_mat.download(mat);
}

static void downloadUChar(const GpuMat& d_mat, vector<uchar>& vec)
{
    vec.resize(d_mat.cols);
    Mat mat(1, d_mat.cols, CV_8UC1, (void*)&vec[0]);
    d_mat.download(mat);
}

static void drawSparseFlowArrows(Mat& frame, const vector<Point2f>& prevPts, const vector<Point2f>& nextPts, 
                                 const vector<uchar>& status, Scalar line_color = Scalar(0, 0, 255))
{
    for (size_t i = 0; i < prevPts.size(); ++i)
    {
        if (status[i])
        {
            int line_thickness = 1;
            Point p = prevPts[i];
            Point q = nextPts[i];
            double angle = atan2((double) p.y - q.y, (double) p.x - q.x);
            double hypotenuse = sqrt( (double)(p.y - q.y)*(p.y - q.y) + (double)(p.x - q.x)*(p.x - q.x) );
            if (hypotenuse < 1.0) continue;
            q.x = (int) (p.x - 3 * hypotenuse * cos(angle));
            q.y = (int) (p.y - 3 * hypotenuse * sin(angle));
            line(frame, p, q, line_color, line_thickness);
            p.x = (int) (q.x + 9 * cos(angle + CV_PI / 4));
            p.y = (int) (q.y + 9 * sin(angle + CV_PI / 4));
            line(frame, p, q, line_color, line_thickness);
            p.x = (int) (q.x + 9 * cos(angle - CV_PI / 4));
            p.y = (int) (q.y + 9 * sin(angle - CV_PI / 4));
            line(frame, p, q, line_color, line_thickness);
        }
    }
}

inline bool isFlowCorrect(Point2f u)
{
    return !cvIsNaN(u.x) && !cvIsNaN(u.y) && fabs(u.x) < 1e9 && fabs(u.y) < 1e9;
}

static Vec3b computeColor(float fx, float fy)
{
    static bool first = true;
    const int RY = 15;
    const int YG = 6;
    const int GC = 4;
    const int CB = 11;
    const int BM = 13;
    const int MR = 6;
    const int NCOLS = RY + YG + GC + CB + BM + MR;
    static Vec3i colorWheel[NCOLS];
    if (first)
    {
        int k = 0;
        for (int i = 0; i < RY; ++i, ++k)
            colorWheel[k] = Vec3i(255, 255 * i / RY, 0);
        for (int i = 0; i < YG; ++i, ++k)
            colorWheel[k] = Vec3i(255 - 255 * i / YG, 255, 0);
        for (int i = 0; i < GC; ++i, ++k)
            colorWheel[k] = Vec3i(0, 255, 255 * i / GC);
        for (int i = 0; i < CB; ++i, ++k)
            colorWheel[k] = Vec3i(0, 255 - 255 * i / CB, 255);
        for (int i = 0; i < BM; ++i, ++k)
            colorWheel[k] = Vec3i(255 * i / BM, 0, 255);
        for (int i = 0; i < MR; ++i, ++k)
            colorWheel[k] = Vec3i(255, 0, 255 - 255 * i / MR);
        first = false;
    }
    //
    const float rad = sqrt(fx * fx + fy * fy);
    const float a = atan2(-fy, -fx) / (float) CV_PI;
    const float fk = (a + 1.0f) / 2.0f * (NCOLS - 1);
    const int k0 = static_cast<int>(fk);
    const int k1 = (k0 + 1) % NCOLS;
    const float f = fk - k0;
    Vec3b pix;
    for (int b = 0; b < 3; b++)
    {
        const float col0 = colorWheel[k0][b] / 255.0f;
        const float col1 = colorWheel[k1][b] / 255.0f;
        float col = (1 - f) * col0 + f * col1;
        if (rad <= 1)
            col = 1 - rad * (1 - col);
        else
            col *= .75;
        pix[2 - b] = static_cast<uchar>(255.0 * col);
    }
    return pix;
}

static void drawOpticalFlow(const Mat_<float>& flowx, const Mat_<float>& flowy, Mat& dst, float maxmotion = -1)
{
    dst.create(flowx.size(), CV_8UC3);
    dst.setTo(Scalar::all(0));
    float maxrad = maxmotion;
    if (maxmotion <= 0)
    {
        maxrad = 1;
        for (int y = 0; y < flowx.rows; ++y)
        {
            for (int x = 0; x < flowx.cols; ++x)
            {
                Point2f u(flowx(y, x), flowy(y, x));
                if (!isFlowCorrect(u))
                    continue;
                maxrad = max(maxrad, sqrt(u.x * u.x + u.y * u.y));
            }
        }
    }
    for (int y = 0; y < flowx.rows; ++y)
    {
        for (int x = 0; x < flowx.cols; ++x)
        {
            Point2f u(flowx(y, x), flowy(y, x));
            if (isFlowCorrect(u))
                dst.at<Vec3b>(y, x) = computeColor(u.x / maxrad, u.y / maxrad);
        }
    }
}

static void showDenseOpticalFlow(const char* name, const GpuMat& d_flowx, const GpuMat& d_flowy)
{
    Mat flowx(d_flowx);
    Mat flowy(d_flowy);
    Mat out;
    drawOpticalFlow(flowx, flowy, out, 10);
    imshow(name, out);
}

int ImgProcess::Initialize()
{
    CvCapture *g_capture = cvCreateFileCapture(FS_INPUT_VID_FILE);
    int framenum = 0;
    int maxframecount = (int)cvGetCaptureProperty(g_capture,CV_CAP_PROP_FRAME_COUNT );
    Size framesize = Size((int)cvGetCaptureProperty(g_capture,CV_CAP_PROP_FRAME_WIDTH),
                          (int)cvGetCaptureProperty(g_capture,CV_CAP_PROP_FRAME_HEIGHT));
    Mat mframe;
    GpuMat gframe,ggray,gprev,gdiff,gdiffprev,gbuf1,gbuf2;
    GpuMat d_flowx(framesize,CV_32FC1);
    GpuMat d_flowy(framesize,CV_32FC1);
    GpuMat gprevpts;
    GpuMat gnextpts;
    GpuMat gstatuspts(1,1,CV_8UC1);
    gpu::PyrLKOpticalFlow lk;
    bool useSparseFlow = true;

    namedWindow("OriginalVideo",CV_WINDOW_AUTOSIZE);
    namedWindow("Results",CV_WINDOW_AUTOSIZE);
    while (1)
    {
        IplImage *pframe = cvQueryFrame(g_capture);
        if (!pframe) break;
        //
        mframe = Mat(pframe);
        gframe.upload(mframe);
        gpu::cvtColor(gframe,ggray,CV_RGB2GRAY);
        if (framenum == 0) ggray.copyTo(gprev);
        gpu::subtract(gprev,ggray,gdiff);
        Mat deKernel = getStructuringElement(MORPH_RECT,Size(5,5));
        gpu::morphologyEx(gdiff,gdiff,MORPH_OPEN,deKernel,gbuf1,gbuf2);
        if (framenum == 0) gdiff.copyTo(gdiffprev);
        //
        lk.winSize = Size(7,7);
        if (!useSparseFlow)
        {
            lk.dense(gdiffprev,gdiff,d_flowx,d_flowy);
            showDenseOpticalFlow("Results",d_flowx,d_flowy);
            imshow("OriginalVideo",mframe);
        }
        else if (framenum > 0)
        {
            if (gprevpts.cols == 0)
            {
                //first measurement
                GoodFeaturesToTrackDetector_GPU detector(100,0.01,0);
                detector(gdiffprev,gprevpts);
            }
            lk.sparse(gdiffprev,gdiff,gprevpts,gnextpts,gstatuspts);
            vector<Point2f> vecPrevPts(gprevpts.cols);
            downloadFloat(gprevpts,vecPrevPts);
            vector<Point2f> vecNextPts(gnextpts.cols);
            downloadFloat(gnextpts,vecNextPts);
            vector<uchar> vecPtsStatus(gstatuspts.cols);
            downloadUChar(gstatuspts,vecPtsStatus);
            drawSparseFlowArrows(mframe,vecPrevPts,vecNextPts,vecPtsStatus,Scalar(255,0,0));
            imshow("Results",mframe);
            cout << "framenum= " << framenum << endl;
            cout << "prevpts count= " << gprevpts.cols << endl;
            copyPrintTrackedPoints(vecPtsStatus,vecNextPts,gprevpts);
        }
        //
        //shift current copies of data as the previous copies for next iteration
        ggray.copyTo(gprev);
        gdiff.copyTo(gdiffprev);        
        framenum++;
        //        
        char c = cvWaitKey(1);
        if (c == 27) break;
    }
    return 0;
}

