#include "imgprocess.h"

static inline bool IsValidFlow(Point2f flowvec)
{
    return !cvIsNaN(flowvec.x) && !cvIsNaN(flowvec.y) && fabs(flowvec.x) < 1e9 && fabs(flowvec.y) < 1e9;
}

static void MouseClickCallback(int event,int x,int y,int flags,void* userdata)
{
    if  (event == EVENT_LBUTTONDOWN) cout << "Left button position (" << x << ", " << y << ")" << endl;
    else if (event == EVENT_RBUTTONDOWN) cout << "Right buttonposition (" << x << ", " << y << ")" << endl;
    else if (event == EVENT_MBUTTONDOWN) cout << "Middle button position (" << x << ", " << y << ")" << endl;
    //else if (event == EVENT_MOUSEMOVE) cout << "Mouse move position (" << x << ", " << y << ")" << endl;
}

static void ForTrainingSetupOnly(const string &windowname,const string &framefilename,Mat &calibframe)
{
    imwrite(framefilename,calibframe);
    imshow(windowname,calibframe);
    setMouseCallback(windowname,MouseClickCallback,NULL);
    while (1) char c = cvWaitKey(1);
    return;
}

PFilter::PFilter()
{
    PATH_ON_DISK = "/home/mit/projects/pltrk";
    FS_INPUT_VID_FILE = "/home/mit/Videos/IR-Clip-Short.mov";
    PRETRAINED_SEGMENT_CLASSFR = true;
    FGND_CLASSFR_THRESH = 127;
    TRACK_RECT_DIM = 20;
    ObjPosition.x = -1.; ObjPosition.y = -1.;
    MOTION_STD_DEV = 4.;
    MAX_PARTICLES = 100;
    SLEEP_BTWN_FRAMES = 1;
    Particles = new Point3f[MAX_PARTICLES];
    pyrlk.winSize = Size(7,7);
    pckcf = new TSegment(TSegment::MLP_TYPE,TSegment::TEXTURE_BY_COLOR);
    gpu::setDevice(0);
}

PFilter::~PFilter()
{
    delete [] Particles;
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

Point2f PFilter::GetForegroundCenterOfMass(Rect trackingRect,Mat &ForeMask)
{
    int forepoints = 0;
    Point2f centerOfMass(0.,0.);
    for (int yrow = 0;yrow < ForeMask.rows;++yrow)
    {
        for (int xcol = 0;xcol < ForeMask.cols;++xcol)
        {
            if (ForeMask.at<uchar>(yrow,xcol) < FGND_CLASSFR_THRESH)
            {
                //this pixel belongs to foreground
                forepoints++;
                centerOfMass.x += xcol + trackingRect.x;
                centerOfMass.y += yrow + trackingRect.y;
            }
        }
    }
    if (forepoints == 0)
        return Point2f(trackingRect.x + trackingRect.width/2.,trackingRect.y + trackingRect.height/2.);
    else
        return Point2f(centerOfMass.x/forepoints,centerOfMass.y/forepoints);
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

Point2f PFilter::GetAvgForegroundFlowPoint(Rect trackingRect,Mat &ForeMask,GpuMat& gflowU,GpuMat& gflowV)
{
    int validpts = 0;
    float cumFlowWeight = 0.;
    Point2f avgWeightedForeFP(0.,0.);
    Mat matU(gflowU), matV(gflowV); //download component gpumats to cpu
    for (int yrow = 0;yrow < ForeMask.rows;++yrow)
    {
        for (int xcol = 0;xcol < ForeMask.cols;++xcol)
        {
            if (ForeMask.at<uchar>(yrow,xcol) < FGND_CLASSFR_THRESH)
            {
                //this pixel belongs to foreground
                float ucomp = matU.at<float>(yrow + trackingRect.y,xcol + trackingRect.x);
                float vcomp = matV.at<float>(yrow + trackingRect.y,xcol + trackingRect.x);
                Point2f flowvector(ucomp,vcomp);
                if (IsValidFlow(flowvector))
                {
                    validpts++;
                    float flowWeight = 1.; //sqrt(flowvector.x * flowvector.x + flowvector.y * flowvector.y);
                    cumFlowWeight += flowWeight;
                    avgWeightedForeFP.x += (xcol + trackingRect.x)*flowWeight;
                    avgWeightedForeFP.y += (yrow + trackingRect.y)*flowWeight;                    
                }
            }
        }
    }
    if (cumFlowWeight == 0.) cumFlowWeight = 1.;
    avgWeightedForeFP.x /= cumFlowWeight;
    avgWeightedForeFP.y /= cumFlowWeight;
    cout << "GetAvgFP... validpts=" << validpts << " cumFlowWeight=" << cumFlowWeight 
         << " avgFP=" << avgWeightedForeFP << endl;
    return avgWeightedForeFP;
}

int PFilter::FindHeaviestParticle()
{
    float maxweight = 0.;
    int heaviest = -1;
    for (int i = 0;i < MAX_PARTICLES;++i)
        if (Particles[i].z >= maxweight)
        {
            maxweight = Particles[i].z; 
            heaviest = i;
        }
    return heaviest;
}

void PFilter::TrainSegmentationClassifier(const string &pathOnDisk,Mat &calibframe)
{
    if (PRETRAINED_SEGMENT_CLASSFR)
        pckcf->LoadPretrainedModel(pathOnDisk);
    else
    {
        vector<Rect> backRegions,foreRegions,conflictRegions;
        if (FS_INPUT_VID_FILE == "/home/mit/Videos/IR-Clip-Short.mov")
        {
            //test-case video1 regions
            backRegions.push_back(Rect(Point(528,96),Point(653,149)));
            backRegions.push_back(Rect(Point(720,148),Point(837,401)));
            backRegions.push_back(Rect(Point(155,189),Point(181,213)));
            backRegions.push_back(Rect(Point(108,192),Point(215,250)));
            //
            foreRegions.push_back(Rect(Point(398,141),Point(418,161)));
            foreRegions.push_back(Rect(Point(614,197),Point(625,231)));
            foreRegions.push_back(Rect(Point(506,152),Point(520,165)));
            foreRegions.push_back(Rect(Point(366,160),Point(381,178)));
            foreRegions.push_back(Rect(Point(560,263),Point(576,288)));
        }
        pckcf->TrainClassifier(pathOnDisk,calibframe,backRegions,foreRegions,conflictRegions);
    }
}

Rect PFilter::GetInitialHOGTrackingRect(Mat &trackFrame)
{
    //HOGDescriptor method
    Rect rcandidate;
    vector<Rect> found;
    cv::HOGDescriptor hog;
    hog.setSVMDetector(cv::HOGDescriptor::getDefaultPeopleDetector());
    hog.detectMultiScale(trackFrame,found,0,Size(8,8),Size(32,32),1.05,2);
    for(size_t i=0;i < found.size();i++)
    {
        rcandidate = found[i];
        break;
    }
    FixTrackRectangleBounds(trackFrame,rcandidate);
    cout << "GetInitialTrackingRect... tracking rect=" << rcandidate << endl;
    rectangle(mdisplayframe,rcandidate.tl(),rcandidate.br(),cv::Scalar(0,255,0),2);
    return rcandidate;
}

Rect PFilter::GetTrackingRectFromUpdatedObjPosition(Mat &trackFrame)
{
    float minx = ObjPosition.x - TRACK_RECT_DIM;
    float maxx = ObjPosition.x + TRACK_RECT_DIM;
    float miny = ObjPosition.y - TRACK_RECT_DIM;
    float maxy = ObjPosition.y + TRACK_RECT_DIM;
    Rect rcandidate(minx,miny,maxx-minx,maxy-miny);
    FixTrackRectangleBounds(trackFrame,rcandidate);
    cout << "GetTrackingRectFromUpdatedObjPosition... tracking rect=" << rcandidate << endl;
    rectangle(mdisplayframe,rcandidate.tl(),rcandidate.br(),cv::Scalar(0,255,0),2);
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

Point2f PFilter::MeasuredPosition(Mat &trackFrame,Rect trackingRect)
{
    Point2f measuredpos;
    //find foreground pixel mask
    Mat MatMaskRef(trackingRect.height,trackingRect.width,CV_8UC1);
    Mat MatMultiMaskRef(trackingRect.height,trackingRect.width,CV_8UC3);
    pckcf->RunClassifier(trackFrame,trackingRect,MatMaskRef,MatMultiMaskRef);
    //measuredpos = GetForegroundCenterOfMass(trackingRect,MatMaskRef);
    //
    //find opt flow components
    gframe.upload(trackFrame);
    gpu::cvtColor(gframe,ggray,CV_RGB2GRAY);
    if (gprev.data == 0) ggray.copyTo(gprev);
    gpu::subtract(gprev,ggray,gdiff);
    Mat deKernel = getStructuringElement(MORPH_RECT,Size(5,5));
    gpu::morphologyEx(gdiff,gdiff,MORPH_OPEN,deKernel,gbuf1,gbuf2);
    if (gdiffprev.data == 0) gdiff.copyTo(gdiffprev);
    pyrlk.dense(gdiffprev,gdiff,gflowU,gflowV);
    //measuredpos = GetMaxFlowPoint(trackingRect,gflowU,gflowV);   
    measuredpos = GetAvgForegroundFlowPoint(trackingRect,MatMaskRef,gflowU,gflowV);
    //
    cout << "MeasuredPosition..." << measuredpos << endl;
    //circle(mdisplayframe,measuredpos,10,Scalar(0,255,0),3);
    imshow("maskout",MatMaskRef);
    //
    //shift current copies of data as the previous copy for next iteration
    ggray.copyTo(gprev);
    gdiff.copyTo(gdiffprev);
    return measuredpos;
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
    Point3f* newParticleSet = new Point3f[MAX_PARTICLES];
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
                break;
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
    int heaviest = FindHeaviestParticle();
    //new obj position
    if (heaviest != -1)
    {
        ObjPosition.x =  Particles[heaviest].x;
        ObjPosition.y =  Particles[heaviest].y;
        cout << "UpdateObjPosition... heaviest weight=" << Particles[heaviest].z << " index=" << heaviest << endl;
        cout << "UpdateObjPosition... new ObjPosition=" << ObjPosition << endl;
        //circle(mdisplayframe,ObjPosition,10,Scalar(0,0,255),3);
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
        Rect trackingRect;
        if (framenum == 0)
        {
            //ForTrainingSetupOnly("Results","trainframe.bmp",mframe);
            TrainSegmentationClassifier(PATH_ON_DISK,mframe);
            trackingRect = GetInitialHOGTrackingRect(mframe);
            InitializeParticlesAndObjPosition(trackingRect);
        }
        else trackingRect = GetTrackingRectFromUpdatedObjPosition(mframe);
        cout << "forward prediction..." << endl;
        ForwardPredictParticles();
        cout << "measurement step..." << endl;
        Point2f measuredPos = MeasuredPosition(mframe,trackingRect);
        cout << "weighting step..." << endl;
        float weightsum = WeighParticlesByMeasuredPosition(measuredPos);
        cout << "resampling step..." << endl;
        ResampleParticlesByWeight(weightsum);
        UpdateObjPositionFromHeavyParticles();
        //
        //display
        imshow("Results",mdisplayframe);       
        framenum++;
        char c = cvWaitKey(SLEEP_BTWN_FRAMES);
        if (c == 27) break;
    }
    return 0;
}

