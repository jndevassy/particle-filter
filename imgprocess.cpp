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

PFilter::PFilter()
{
    PATH_ON_DISK = "/home/mit/projects/pltrk";
    FS_INPUT_VID_FILE = "/home/mit/Videos/IR-Clip-Short.mov";
    FEATURE_MAX_COUNT = 500;
    TRACK_RECT_DIM = 20;
    ObjPosition.x = -1.; ObjPosition.y = -1.;
    MOTION_STD_DEV = 4.;
    MAX_PARTICLES = 100;
    SLEEP_BTWN_FRAMES = 1;
    Particles = new Point3f[MAX_PARTICLES];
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

Point2f PFilter::GetAvgFlowPoint(Rect trackingRect,vector<Point2f> &trackedPoints)
{
    int numpoints = 0;
    Point2f avgFP(0.,0.);
    for( size_t i = 0; i < trackedPoints.size(); i++ )
    {
        numpoints++;
        avgFP.x += (trackedPoints[i].x + trackingRect.x);
        avgFP.y += (trackedPoints[i].y + trackingRect.y);            
    }
    avgFP.x = avgFP.x/numpoints;
    avgFP.y = avgFP.y/numpoints;
    cout << "GetAvgFlowPoint..." << avgFP << endl;
    return avgFP;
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

Point2f PFilter::MeasuredPosition(Mat &trackFrame,Rect trackingRect)
{
    Size winSize(31,31);
    cv::TermCriteria termcrit(cv::TermCriteria::COUNT | cv::TermCriteria::EPS,20,0.03);
    if(!flowPoints[0].empty())
    {
        vector<uchar> status;
        vector<float> err;
        if (mprev.empty()) mgray.copyTo(mprev);
        calcOpticalFlowPyrLK(mprev,mgray,flowPoints[0],flowPoints[1],status,err,winSize,3,termcrit,0,0.001);
        size_t i, k;
        for(i = k = 0; i < flowPoints[1].size(); i++)
        {
            if(!status[i]) continue;
            flowPoints[1][k++] = flowPoints[1][i];
            circle(mdisplayframe,flowPoints[1][i],3,Scalar(0,255,0),-1,8);
        }
        flowPoints[1].resize(k);
    }
    if (flowPoints[1].size() < (size_t)FEATURE_MAX_COUNT)
    {
        vector<Point2f> tmp;
        cornerSubPix(mgray,tmp,winSize,Size(-1,-1),termcrit);
        flowPoints[1].push_back(tmp[0]);
    }
    Point2f measuredPos = GetAvgFlowPoint(trackingRect,flowPoints[0]);
    std::swap(flowPoints[1],flowPoints[0]);
    cv::swap(mprev,mgray);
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
    Size subPixWinSize(10,10);
    cv::TermCriteria termcrit(cv::TermCriteria::COUNT | cv::TermCriteria::EPS,20,0.03);
    namedWindow("Results",CV_WINDOW_AUTOSIZE);
    cap.open(FS_INPUT_VID_FILE);
    int framenum = 0;
    while (1)
    {
        cout << "framenum= " << framenum << endl;
        cap >> mframe;
        if(mframe.empty()) break;
        resize(mframe,mframe,Size(),0.5,0.5);
        mframe.copyTo(mdisplayframe);
        cv::cvtColor(mframe,mgray,cv::COLOR_BGR2GRAY);
        Rect trackingRect;
        if (framenum == 0)
        {
            trackingRect = GetInitialHOGTrackingRect(mframe);
            InitializeParticlesAndObjPosition(trackingRect);
            cv::goodFeaturesToTrack(mgray,flowPoints[1],FEATURE_MAX_COUNT,0.01,10,Mat(),3,0,0.04);
            cv::cornerSubPix(mgray,flowPoints[1],subPixWinSize,Size(-1,-1),termcrit);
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

