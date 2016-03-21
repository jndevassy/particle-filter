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


inline bool isFlowCorrect(Point2f u)
{
    return !cvIsNaN(u.x) && !cvIsNaN(u.y) && fabs(u.x) < 1e9 && fabs(u.y) < 1e9;
}

static Vec3b computeColor(float fx, float fy)
{
    static bool first = true;
    // relative lengths of color transitions:
    // these are chosen based on perceptual similarity
    // (e.g. one can distinguish more shades between red and yellow
    //  than between yellow and green)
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
            col = 1 - rad * (1 - col); // increase saturation with radius
        else
            col *= .75; // out of range
        pix[2 - b] = static_cast<uchar>(255.0 * col);
    }
    return pix;
}

static void drawOpticalFlow(const Mat_<float>& flowx, const Mat_<float>& flowy, Mat& dst, float maxmotion = -1)
{
    dst.create(flowx.size(), CV_8UC3);
    dst.setTo(Scalar::all(0));
    // determine motion range:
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

static void showFlow(const char* name, const GpuMat& d_flowx, const GpuMat& d_flowy)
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
    int framecount = (int)cvGetCaptureProperty(g_capture,CV_CAP_PROP_FRAME_COUNT );
    Size fsize = Size(
        (int)cvGetCaptureProperty(g_capture,CV_CAP_PROP_FRAME_WIDTH),
        (int)cvGetCaptureProperty(g_capture,CV_CAP_PROP_FRAME_HEIGHT));

    Mat mframe, mdiff, mfilt, mout, mbuf1, mbuf2, matout;
    GpuMat gbuff, gframe, ggray, gprev, gdiff, gdiffprev, gkey, gdesc, gstatus,gbuf1,gbuf2;
    gpu::PyrLKOpticalFlow lk;

    namedWindow("VideoOut",CV_WINDOW_AUTOSIZE);
    while (1)
    {
        IplImage *pframe = cvQueryFrame(g_capture);
        if (!pframe) break;

        mframe = Mat(pframe);
        gframe.upload(mframe);
        gpu::resize(gframe,gbuff,Size(640,480));
        gpu::cvtColor(gbuff,ggray,CV_RGB2GRAY);
        if (gprev.data == NULL) ggray.copyTo(gprev);
        gpu::subtract(gprev,ggray,gdiff);
        Mat deKernel = getStructuringElement(MORPH_RECT, Size(5, 5));
        gpu::morphologyEx(gdiff,gdiff,MORPH_OPEN,deKernel,gbuf1,gbuf2);
        if (gdiffprev.data == NULL) gdiff.copyTo(gdiffprev);

        GpuMat d_frame0(gdiffprev);
        GpuMat d_frame1(gdiff);
        GpuMat d_flowx(ggray.size(), CV_32FC1);
        GpuMat d_flowy(ggray.size(), CV_32FC1);
        GpuMat prevpts(1,1000,CV_32FC2);
        GpuMat nextpts(1,1000,CV_32FC2);

        lk.winSize = Size(7, 7);
        lk.dense(d_frame0, d_frame1, d_flowx, d_flowy);
        //lk.sparse(d_frame0, d_frame1, prevpts, nextpts, gstatus);
        showFlow("optflow", d_flowx, d_flowy);
        ggray.copyTo(gprev);
        gdiff.copyTo(gdiffprev);
        ggray.download(mout);
        imshow("VideoOut",mout);
        
        char c = cvWaitKey(1);
        if (c == 27) break;
    }
    return 0;
}
