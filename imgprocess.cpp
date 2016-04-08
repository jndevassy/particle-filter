#include "imgprocess.h"

static inline bool IsValidFlow(Point2f flowvec)
{
    return !cvIsNaN(flowvec.x) && !cvIsNaN(flowvec.y) && fabs(flowvec.x) < 1e9 && fabs(flowvec.y) < 1e9;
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
        if (rad <= 1) col = 1 - rad * (1 - col);
        else col *= .75;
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
                if (!IsValidFlow(u)) continue;
                maxrad = max(maxrad, sqrt(u.x * u.x + u.y * u.y));
            }
        }
    }
    for (int y = 0; y < flowx.rows; ++y)
    {
        for (int x = 0; x < flowx.cols; ++x)
        {
            Point2f u(flowx(y, x), flowy(y, x));
            if (IsValidFlow(u)) dst.at<Vec3b>(y, x) = computeColor(u.x / maxrad, u.y / maxrad);
        }
    }
}

static void showDenseOpticalFlow(const char* name, Rect trackingRect, const GpuMat& d_flowx, const GpuMat& d_flowy)
{
    Mat flowx(d_flowx);
    Mat flowy(d_flowy);
    Mat out;
    drawOpticalFlow(flowx, flowy, out, 10);
    rectangle(out,trackingRect.tl(),trackingRect.br(),cv::Scalar(0,255,0),5);    
    imshow(name, out);
}

PFilter::PFilter()
{
    FS_INPUT_VID_FILE = "/home/mit/Videos/IR-Clip-Short.mov";
    TRACK_RECT_DIM = 50;
    ObjPosition.x = -1.; ObjPosition.y = -1.;
    MOTION_STD_DEV = 10.;
    MAX_PARTICLES = 100;
    Particles = new Point3f[MAX_PARTICLES];
    pyrlk.winSize = Size(7,7);
    gpu::setDevice(0);
}

PFilter::~PFilter()
{
    delete [] Particles;
}

Point2f PFilter::GetMaxFlowPoint(Rect trackingRect,GpuMat& gflowU,GpuMat& gflowV)
{
    float maxflow = 0.;
    Point2f maxflowpoint(trackingRect.x + trackingRect.width/2.,trackingRect.y + trackingRect.height/2.);
    Mat matU(gflowU), matV(gflowV); //download component gpumats to cpu
    int startrow = trackingRect.y;
    int maxrows = trackingRect.y + trackingRect.height;
    int startcol = trackingRect.x;
    int maxcols = trackingRect.x + trackingRect.width;
    for (int yrow = startrow;yrow < maxrows;++yrow)
    {
        for (int xcol = startcol;xcol < maxcols;++xcol)
        {
            float ucomp = matU.at<float>(yrow,xcol);
            float vcomp = matV.at<float>(yrow,xcol);
            Point2f flowvector(ucomp,vcomp);
            if (IsValidFlow(flowvector))
            {
                float flow = sqrt(flowvector.x * flowvector.x + flowvector.y * flowvector.y);
                if (flow > maxflow) 
                {
                    maxflow = flow;
                    maxflowpoint = Point2f(xcol,yrow);
                }
            }
        }
    }
    return maxflowpoint;
}

void PFilter::FixTrackRectangleBounds(Mat &mframe,Rect &trackingRect)
{
    if (trackingRect.x < 0) trackingRect.x = 0;
    if (trackingRect.y < 0) trackingRect.y = 0;
    if (trackingRect.width < 0) trackingRect.width = 0;
    if (trackingRect.height < 0) trackingRect.height = 0;
    if (trackingRect.x+trackingRect.width > mframe.cols) trackingRect.width=mframe.cols-trackingRect.x;
    if (trackingRect.y+trackingRect.height > mframe.rows) trackingRect.height=mframe.rows-trackingRect.y;
    if (trackingRect.width >= 2*TRACK_RECT_DIM)
    {
        trackingRect.width = 2*TRACK_RECT_DIM;
    }
    else
    {
        trackingRect.x -= 2*TRACK_RECT_DIM - trackingRect.width;
        trackingRect.width = 2*TRACK_RECT_DIM;
    }
    if (trackingRect.height >= 2*TRACK_RECT_DIM)
    {
        trackingRect.height = 2*TRACK_RECT_DIM;
    }
    else
    {
        trackingRect.y -= 2*TRACK_RECT_DIM - trackingRect.height;
        trackingRect.height = 2*TRACK_RECT_DIM;
    }
}

Rect PFilter::GetInitialHOGTrackingRect()
{
    //HOGDescriptor method
    Rect rcandidate;
    vector<Rect> found;
    cv::HOGDescriptor hog;
    hog.setSVMDetector(cv::HOGDescriptor::getDefaultPeopleDetector());
    hog.detectMultiScale(mframe,found,0,Size(8,8),Size(32,32),1.05,2);
    for(size_t i=0;i < found.size();i++)
    {
        rcandidate = found[i];
        break;
    }
    FixTrackRectangleBounds(mframe,rcandidate);
    cout << "GetInitialTrackingRect... tracking rect=" << rcandidate << endl;
    rectangle(mdisplayframe,rcandidate.tl(),rcandidate.br(),cv::Scalar(0,255,0),2);
    return rcandidate;
}

Rect PFilter::GetTrackingRectFromUpdatedObjPosition()
{
    float minx = ObjPosition.x - TRACK_RECT_DIM;
    float maxx = ObjPosition.x + TRACK_RECT_DIM;
    float miny = ObjPosition.y - TRACK_RECT_DIM;
    float maxy = ObjPosition.y + TRACK_RECT_DIM;
    Rect rcandidate(minx,miny,maxx-minx,maxy-miny);
    FixTrackRectangleBounds(mframe,rcandidate);
    rectangle(mdisplayframe,rcandidate.tl(),rcandidate.br(),cv::Scalar(0,255,0),2);
    cout << "GetTrackingRectFromUpdatedObjPosition... tracking rect=" << rcandidate << endl;
    return rcandidate;
}

void PFilter::InitializeParticlesAndObjPosition(Rect trackingRect)
{
    //init object position
    ObjPosition = Point2f(trackingRect.x + trackingRect.width/2.,trackingRect.y + trackingRect.height/2.);
    cout << "InitializeParticlesAndObjPosition... ObjPosition=" << ObjPosition << endl;
    //init particles using object position    
    for (int i = 0;i < MAX_PARTICLES;++i)
    {
        Particles[i].x = ObjPosition.x; 
        Particles[i].y = ObjPosition.y;
        Particles[i].z = 1./MAX_PARTICLES; //weight
    }    
}

void PFilter::ForwardPredictParticles()
{
    //move particles forward from where they are now
    static std::random_device randdevice;
    static std::mt19937 randgen(randdevice());
    std::normal_distribution<> normDist(0,MOTION_STD_DEV); //mean=0,std_dev
    for (int i = 0;i < MAX_PARTICLES;++i)
    {
        Particles[i].x += normDist(randgen); 
        Particles[i].y += normDist(randgen);
        Particles[i].z = 1./MAX_PARTICLES; //weight
        circle(mdisplayframe,Point2f(Particles[i].x,Particles[i].y),2,Scalar(255,0,0),2);
    }
}

Point2f PFilter::MeasuredPosition(Rect trackingRect)
{
    gframe.upload(mframe);
    gpu::cvtColor(gframe,ggray,CV_RGB2GRAY);
    if (gprev.data == 0) ggray.copyTo(gprev);
    gpu::subtract(gprev,ggray,gdiff);
    Mat deKernel = getStructuringElement(MORPH_RECT,Size(5,5));
    gpu::morphologyEx(gdiff,gdiff,MORPH_OPEN,deKernel,gbuf1,gbuf2);
    if (gdiffprev.data == 0) gdiff.copyTo(gdiffprev);
    //find flow components
    pyrlk.dense(gdiffprev,gdiff,gflowU,gflowV);
    showDenseOpticalFlow("showDenseOpticalFlow",trackingRect,gflowU,gflowV);
    Point2f maxflowpoint = GetMaxFlowPoint(trackingRect,gflowU,gflowV);   
    circle(mdisplayframe,maxflowpoint,10,Scalar(0,255,0),3);
    cout << "MeasuredPosition... maxflowpoint=" << maxflowpoint << endl;
    //shift current copies of data as the previous copy for next iteration
    ggray.copyTo(gprev);
    gdiff.copyTo(gdiffprev); 
    return maxflowpoint;
}

float PFilter::WeighParticlesByMeasuredPosition(Point2f measuredPos)
{
    //use measured position to weigh particles
    float weightsum = 0.;
    for (int i = 0;i < MAX_PARTICLES;++i)
    {
        float dx = measuredPos.x - Particles[i].x;
        float dy = measuredPos.y - Particles[i].y;
        float sqrdistance = dx*dx + dy*dy;
        float weight = exp(-sqrdistance/(2*MOTION_STD_DEV*MOTION_STD_DEV));
        Particles[i].z = weight;
        weightsum += weight;
    }
    return weightsum;    
}

void PFilter::ResampleParticlesByWeight(float weightsum)
{
    static std::random_device randdevice;
    static std::mt19937 randgen(randdevice());
    std::uniform_real_distribution<> real_dist(0,1);
    //find heaviest particle
    float maxweight = 0.;
    int heaviest = -1;
    for (int i = 0;i < MAX_PARTICLES;++i)
        if (Particles[i].z >= maxweight)
        {
            maxweight = Particles[i].z; 
            heaviest = i;
        }
    //
    Point3f* newParticleSet = new Point3f[MAX_PARTICLES];
    if (heaviest != -1)
    {
        //sample/copy just the heaviest particle
        for (int i = 0;i < MAX_PARTICLES;++i)
        {
            newParticleSet[i].x = Particles[heaviest].x;
            newParticleSet[i].y = Particles[heaviest].y;
            newParticleSet[i].z = Particles[heaviest].z;
            circle(mdisplayframe,Point2f(newParticleSet[i].x,newParticleSet[i].y),1,Scalar(0,0,255),1);
        }
    }
    else
    {
        for (int i = 0;i < MAX_PARTICLES;++i)
        {
            float randthreshold = weightsum * real_dist(randgen);
            float samplesum = 0.;
            for (int samplefinder = 0;samplefinder < MAX_PARTICLES;++samplefinder)
            {
                samplesum += Particles[samplefinder].z;//weight
                if (samplesum >= randthreshold) //heavier particles are more likely to cause a threshold overflow
                {
                    //copy location over --ie sample this particle
                    newParticleSet[i].x = Particles[samplefinder].x;
                    newParticleSet[i].y = Particles[samplefinder].y;
                    newParticleSet[i].z = Particles[samplefinder].z;
                    circle(mdisplayframe,Point2f(newParticleSet[i].x,newParticleSet[i].y),1,Scalar(0,0,255),1);
                }
            }
        }
    }
    //swap
    delete [] Particles;
    Particles = newParticleSet;    
}

Point2f PFilter::UpdateObjPositionFromHeavyParticles()
{
    //use heaviest particle as new object position
    float maxweight = 0.;
    int heaviest = -1;
    for (int i = 0;i < MAX_PARTICLES;++i)
        if (Particles[i].z >= maxweight)
        {
            maxweight = Particles[i].z; 
            heaviest = i;
        }
    //new obj position
    if (heaviest != -1)
    {
        ObjPosition.x =  Particles[heaviest].x;
        ObjPosition.y =  Particles[heaviest].y;
        cout << "UpdateObjPosition... heaviest weight=" << maxweight << " index=" << heaviest << endl;
        cout << "UpdateObjPosition... new ObjPosition=" << ObjPosition << endl;
        circle(mdisplayframe,ObjPosition,10,Scalar(0,0,255),3);
    }
}

int PFilter::Run()
{
    CvCapture *g_capture = cvCreateFileCapture(FS_INPUT_VID_FILE);
    int framenum = 0;
    int maxframecount = (int)cvGetCaptureProperty(g_capture,CV_CAP_PROP_FRAME_COUNT );
    Size framesize = Size((int)cvGetCaptureProperty(g_capture,CV_CAP_PROP_FRAME_WIDTH),
                          (int)cvGetCaptureProperty(g_capture,CV_CAP_PROP_FRAME_HEIGHT));
    namedWindow("Results",CV_WINDOW_AUTOSIZE);
    while (1)
    {
        cout << "framenum= " << framenum << endl;
        IplImage *pframe = cvQueryFrame(g_capture);
        if (!pframe) break;
        //
        mframe = Mat(pframe);
        resize(mframe,mframe,Size(),0.5,0.5);
        mframe.copyTo(mdisplayframe);
        //
        Rect trackingRect;
        if (framenum == 0)
        {
            //find track points for object and init partciles and object position
            trackingRect = GetInitialHOGTrackingRect();
            InitializeParticlesAndObjPosition(trackingRect);
        }
        else
        {
            //use existing partciles and current object position to find new track points for object
            trackingRect = GetTrackingRectFromUpdatedObjPosition();
        }
        cout << "forward prediction..." << endl;
        ForwardPredictParticles();
        cout << "measurement step..." << endl;
        Point2f measuredPos = MeasuredPosition(trackingRect);
        cout << "weighting step..." << endl;
        float weightsum = WeighParticlesByMeasuredPosition(measuredPos);
        cout << "resampling step..." << endl;
        ResampleParticlesByWeight(weightsum);
        UpdateObjPositionFromHeavyParticles();
        //
        //display
        imshow("Results",mdisplayframe);       
        framenum++;
        char c = cvWaitKey(1);
        if (c == 27) break;
    }
    return 0;
}

