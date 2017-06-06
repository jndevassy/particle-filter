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

static void reposition(Rect &trackingRect,vector<Point2f> &trackedPoints)
{
    for( size_t i = 0; i < trackedPoints.size(); i++ )
    {
        trackedPoints[i].x += trackingRect.x;
        trackedPoints[i].y += trackingRect.y;
    }
}

PFilter::PFilter()
{
    PATH_ON_DISK = "/home/mit/projects/pltrk";
    FS_INPUT_VID_FILE = "/home/mit/Videos/IR-Clip-Short.mov";
    FEATURE_MAX_COUNT = 15;
    TRACK_RECT_DIM = 20;
    ObjPosition.x = -1.; ObjPosition.y = -1.;
    MOTION_STD_DEV = 4.;
    MAX_PARTICLES = 100;
    SLEEP_BTWN_FRAMES = 100;
    Particles = new Point3f[MAX_PARTICLES];
    dof = createOptFlow_DualTVL1();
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

Point2f PFilter::GetSparseFlowPoint(Rect trackingRect,vector<Point2f> &trackedPoints)
{
    int numpoints = 0;
    Point2f flowpoint(0.,0.);
    for (size_t i = 0; i < trackedPoints.size(); i++)
    {
        if (IsValidFlow(flowpoint))
        {
            numpoints++;
            flowpoint.x += (trackedPoints[i].x + trackingRect.x);
            flowpoint.y += (trackedPoints[i].y + trackingRect.y);
        }
    }
    if (numpoints == 0) numpoints = 1;
    flowpoint.x = flowpoint.x/numpoints;
    flowpoint.y = flowpoint.y/numpoints;
    //flowpoint.x = (trackedPoints[0].x + trackingRect.x);
    //flowpoint.y = (trackedPoints[0].y + trackingRect.y);  
    cout << "GetSparseFlowPoint..." << flowpoint << endl;
    return flowpoint;
}

Point2f PFilter::GetDenseFlowPoint(Rect trackingRect,Mat &compositeFlow)
{
    int validpts = 0;
    float cumWeight = 0.;
    Point2f flowpoint(0.,0.);
    Mat flows[2];
    cv::split(compositeFlow,flows);
    for (int yrow = 3; yrow < compositeFlow.rows-3; ++yrow)
    {
        for (int xcol = 3; xcol < compositeFlow.cols-3; ++xcol)
        {
            float ucomp = flows[0].at<float>(yrow,xcol);
            float vcomp = flows[1].at<float>(yrow,xcol);
            Point2f flowvector(ucomp,vcomp);
            if (IsValidFlow(flowvector))
            {
                float flowWeight = sqrt(flowvector.x * flowvector.x + flowvector.y * flowvector.y);
                if (flowWeight > 0.)
                {
                    validpts++;
                    float weight = 1.; //flowWeight;
                    cumWeight += weight;
                    flowpoint.x += (xcol + trackingRect.x)*weight;
                    flowpoint.y += (yrow + trackingRect.y)*weight;
                }
            }
        }
    }
    if (validpts == 0) 
    { 
        flowpoint.x = trackingRect.x + trackingRect.width/2.;
        flowpoint.y = trackingRect.y + trackingRect.height/2.;
    }
    else
    {
        flowpoint.x /= cumWeight;
        flowpoint.y /= cumWeight;
    }
    cout << "GetSparseFlowPoint... cumWeight=" << cumWeight << " flowpoint=" << flowpoint << endl;
    return flowpoint;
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

Point2f PFilter::MeasuredPosition(int framenum,Mat &trackFrame,Rect trackingRect)
{
    const int TRK_MAX_COUNT = 15;
    Size winSize(3,3);
    Size subPixWinSize(1,1);
    cv::TermCriteria termcrit(cv::TermCriteria::COUNT | cv::TermCriteria::EPS,20,0.03);
    //
    cv::cvtColor(mframe,mgray,cv::COLOR_BGR2GRAY);
    if (framenum == 0) mgray.copyTo(mprev);
    cv::subtract(mprev,mgray,mdiff);
    Mat deKernel = getStructuringElement(MORPH_RECT,Size(5,5));
    cv::morphologyEx(mdiff,mdiff,MORPH_OPEN,deKernel);
    if (framenum == 0) mdiff.copyTo(mdiffprev);
    //find opt flow components
    //SPARSE:
    Mat crop_mprev = mprev(trackingRect);
    Mat crop_mgray = mgray(trackingRect);
    if (framenum == 0)
    {
        goodFeaturesToTrack(crop_mgray,flowPoints[0],TRK_MAX_COUNT,0.01,1,Mat(),3,0,0.04);
        cornerSubPix(crop_mgray,flowPoints[0],subPixWinSize,Size(-1,-1),termcrit);
        goodFeaturesToTrack(crop_mgray,flowPoints[1],TRK_MAX_COUNT,0.01,1,Mat(),3,0,0.04);
        cornerSubPix(crop_mgray,flowPoints[1],subPixWinSize,Size(-1,-1),termcrit);
    }
    if(!flowPoints[0].empty())
    {
        vector<uchar> status;
        vector<float> err;
        calcOpticalFlowPyrLK(crop_mprev,crop_mgray,flowPoints[0],flowPoints[1],status,err,winSize,3,termcrit,0,0.001);
        size_t i, k;
        for(i = k = 0; i < flowPoints[1].size(); i++)
        {
            if(!status[i]) continue;
            flowPoints[1][k++] = flowPoints[1][i];
            Point2f adj(flowPoints[1][i].x + trackingRect.x,flowPoints[1][i].y + trackingRect.y);
            circle(mdisplayframe,adj,3,Scalar(0,255,255),-1,8);
        }
        flowPoints[1].resize(k);
    }
    //DENSE:
    Mat compositeFlow;
    Mat crop_mdiffprev = mdiffprev(trackingRect);
    Mat crop_mdiff     =     mdiff(trackingRect);
    dof->calc(crop_mdiffprev,crop_mdiff,compositeFlow);
    //
    //SPARSE or DENSE:
    //Point2f measuredPos = GetDenseFlowPoint(trackingRect,compositeFlow);
    Point2f measuredPos = GetSparseFlowPoint(trackingRect,flowPoints[1]);
    cout << "MeasuredPosition..." << measuredPos << endl;
    circle(mdisplayframe,measuredPos,10,Scalar(0,255,0),3);
    //
    std::swap(flowPoints[1],flowPoints[0]);
    mgray.copyTo(mprev);
    mdiff.copyTo(mdiffprev);
    return measuredPos;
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
    VideoCapture cap;
    Size framesize = Size((int)cap.get(CAP_PROP_FRAME_WIDTH),
                          (int)cap.get(CAP_PROP_FRAME_HEIGHT));
    namedWindow("Results",CV_WINDOW_AUTOSIZE);
    cap.open(FS_INPUT_VID_FILE);
    int framenum = 0;
    while (1)
    {
        cout << "framenum= " << framenum << endl;
        cap >> mframe;
        if (mframe.empty()) break;
        resize(mframe,mframe,Size(),0.5,0.5);
        mframe.copyTo(mdisplayframe);
        Rect trackingRect;
        if (framenum == 0)
        {
            trackingRect = GetInitialHOGTrackingRect(mframe);
            InitializeParticlesAndObjPosition(trackingRect);
        }
        else trackingRect = GetTrackingRectFromUpdatedObjPosition(mframe);
        cout << "forward prediction..." << endl;
        ForwardPredictParticles();
        cout << "measurement step..." << endl;
        Point2f measuredPos = MeasuredPosition(framenum,mframe,trackingRect);
        if (measuredPos.x == 0 && measuredPos.y == 0) continue;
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

