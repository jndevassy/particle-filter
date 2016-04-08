#include "imgprocess.h"

PFilter::PFilter()
{
    FS_INPUT_VID_FILE = "/home/mit/Videos/IR-Clip-Short.mov";
    MEASR_STD_DEV = 3.;
    TRACK_OBJ_PTS = 100;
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

void PFilter::UploadFloatGpuMat(GpuMat& gmat,vector<Point2f>& vec)
{
    Mat mat(1,vec.size(),CV_32FC2,(void*)&vec[0]);
    gmat.upload(mat); 
}

void PFilter::UploadUCharGpuMat(GpuMat& gmat,vector<uchar>& vec)
{
    Mat mat(1,vec.size(),CV_8UC1,(void*)&vec[0]);
    gmat.upload(mat); 
}

void PFilter::DownloadFloatGpuMat(const GpuMat& d_mat,vector<Point2f>& vec)
{
    vec.resize(d_mat.cols);
    Mat mat(1,d_mat.cols,CV_32FC2,(void*)&vec[0]);
    d_mat.download(mat);
}

void PFilter::DownloadUCharGpuMat(const GpuMat& d_mat,vector<uchar>& vec)
{
    vec.resize(d_mat.cols);
    Mat mat(1,d_mat.cols,CV_8UC1,(void*)&vec[0]);
    d_mat.download(mat);
}

Point2f PFilter::ComputeCenterOfMass(vector<Point2f> &trkpoints)
{
    cout << "ComputeCenterOfMass 1..." << endl;
    float cx = 0.,cy = 0.;
    int validpts = 0;
    for (size_t i = 0;i < trkpoints.size();++i) 
    {
        cx += trkpoints[i].x; cy += trkpoints[i].y;
        validpts++;
    }
    if (validpts == 0) validpts = 1;
    cx = cx/validpts; cy = cy/validpts; 
    Point2f center(cx,cy);
    cout << "ComputeCenterOfMass 2..." << endl;
    return center;   
}

Rect PFilter::GetInitialTrackingRect(Mat &mframe,Mat &mdisplayframe)
{
    //HOGDescriptor method
    Rect rcandidate(0,0,mframe.cols,mframe.rows);
    Mat cropmframe;
    vector<Rect> found;
    int tries = 0;
    cv::HOGDescriptor hog;
    hog.setSVMDetector(cv::HOGDescriptor::getDefaultPeopleDetector());
    while (tries < 10 && (rcandidate.width > 2*TRACK_RECT_DIM || rcandidate.height > 2*TRACK_RECT_DIM))
    {
        cropmframe = mframe(rcandidate);
        hog.detectMultiScale(cropmframe,found,0,Size(8,8),Size(32,32),1.05,2);
        cout << "GetInitialTrackingRect 1..." << endl;
        for(size_t i=0;i < found.size();i++)
        {
            Rect temp = found[i];
            //fix offsets since we use a cropped frame
            temp.x += rcandidate.x;
            temp.y += rcandidate.y;
            if (temp.x < 0) temp.x = 0;
            if (temp.y < 0) temp.y = 0;
            if (temp.width < 0) temp.width = 0;
            if (temp.height < 0) temp.height = 0;
            if (temp.x+temp.width > mframe.cols) temp.width=mframe.cols-temp.x;
            if (temp.y+temp.height > mframe.rows) temp.height=mframe.rows-temp.y;
            rcandidate = temp;
            cout << "GetInitialTrackingRect 2... tries=" << tries << " tracking rect=" << rcandidate << endl;
            break;
        }
        tries++;
    }
    rectangle(mdisplayframe,rcandidate.tl(),rcandidate.br(),cv::Scalar(0,255,0),3);
    return rcandidate;
}

Rect PFilter::GetTrackingRectFromUpdatedObjPosition(Mat &mframe,Mat &mdisplayframe)
{
    float minx = ObjPosition.x - TRACK_RECT_DIM;
    float maxx = ObjPosition.x + TRACK_RECT_DIM;
    float miny = ObjPosition.y - TRACK_RECT_DIM;
    float maxy = ObjPosition.y + TRACK_RECT_DIM;
    Rect rcandidate(minx,miny,maxx-minx,maxy-miny);
    if (rcandidate.x < 0) rcandidate.x = 0;
    if (rcandidate.y < 0) rcandidate.y = 0;
    if (rcandidate.width < 0) rcandidate.width = 0;
    if (rcandidate.height < 0) rcandidate.height = 0;
    if (rcandidate.x+rcandidate.width > mframe.cols) rcandidate.width=mframe.cols-rcandidate.x;
    if (rcandidate.y+rcandidate.height > mframe.rows) rcandidate.height=mframe.rows-rcandidate.y;
    rectangle(mdisplayframe,rcandidate.tl(),rcandidate.br(),cv::Scalar(0,255,0),3);
    cout << "GetTrackingRectFromUpdatedObjPosition..." << rcandidate << endl;
    return rcandidate;
}

void PFilter::GetObjTrackPointsByRect(Mat &mframe,Mat &mdisplayframe,Rect trackingRect,vector<Point2f> &trkpoints)
{
    //getgoodfeaturestotrack
    GoodFeaturesToTrackDetector_GPU detector(TRACK_OBJ_PTS,0.01,0);
    cout << "GetObjTrackPointsByRect -3... mframe rows=" << mframe.rows << " cols=" << mframe.cols << endl;
    cout << "GetObjTrackPointsByRect -2... rect x=" << trackingRect.x << " y=" << trackingRect.y << 
            " width=" << trackingRect.width << " height=" << trackingRect.height << endl;
    Mat cropped = mframe(trackingRect);
    cout << "GetObjTrackPointsByRect -1..." << cropped.rows << " " << cropped.cols << endl;
    cropgmat.upload(cropped);
    detector(cropgmat,gprevpts);
    DownloadFloatGpuMat(gprevpts,trkpoints);
    cout << "GetObjTrackPointsByRect 1... no of trkpoints= " << trkpoints.size() << endl;
    //fix offset for trkpoints, since we cropped before getting trkpoints
    for (size_t i = 0;i < trkpoints.size();++i) 
    {
        trkpoints[i].x += trackingRect.x;
        trkpoints[i].y += trackingRect.y;
        circle(mdisplayframe,trkpoints[i],2,Scalar(0,0,255),2);
    }
    cout << "GetObjTrackPointsByRect 2..." << endl;
}

void PFilter::InitializeParticlesAndObjPosition(vector<Point2f> &trkpoints)
{
    //init object position
    ObjPosition = ComputeCenterOfMass(trkpoints);
    cout << "InitializeParticlesAndObjPosition 1..." << ObjPosition << endl;
    //init particles using object position    
    static std::random_device randdevice;
    static std::mt19937 randgen(randdevice());
    std::normal_distribution<> normDist(0,MEASR_STD_DEV); //mean=0,std_dev
    for (int i = 0;i < MAX_PARTICLES;++i)
    {
        Particles[i].x = ObjPosition.x + normDist(randgen); 
        Particles[i].y = ObjPosition.y + normDist(randgen);
        Particles[i].z = 1./MAX_PARTICLES; //weight
    }    
    cout << "InitializeParticlesAndObjPosition 2..." << endl;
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
    }
}

void PFilter::MeasureNewObjPoints(vector<Point2f> &trkpoints,vector<Point2f> &nextpoints,vector<uchar> &statuspts)
{
    //upload modified trkpoints
    UploadFloatGpuMat(gprevpts,trkpoints);
    //reset and upload status for trkpoints
    statuspts.resize(TRACK_OBJ_PTS);
    for (size_t i = 0;i < TRACK_OBJ_PTS;++i) 
        statuspts[i] = 1;
    UploadUCharGpuMat(gstatuspts,statuspts);
    //track points
    pyrlk.sparse(gdiffprev,gdiff,gprevpts,gnextpts,gstatuspts);
    DownloadFloatGpuMat(gnextpts,nextpoints);
    DownloadUCharGpuMat(gstatuspts,statuspts);    
}

float PFilter::WeighParticlesByNewObjPoints(vector<Point2f> &trkpoints,vector<Point2f> &nextpoints,vector<uchar> &statuspts)
{
    //copy tracked points over
    vector<Point2f> usabletrkpoints;
    for (size_t i = 0;i < statuspts.size();++i) 
        if (statuspts[i]) usabletrkpoints.push_back(nextpoints[i]);
    cout << "WeighParticlesByNewObjPoints... usabletrkpoints= " << usabletrkpoints.size() << endl;
    //compute new center of mass of object from track points
    Point2f center = (usabletrkpoints.size() > 0) ? ComputeCenterOfMass(usabletrkpoints) : ObjPosition;
    cout << "WeighParticlesByNewObjPoints... new weighting center= " << center << endl;
    //use this center of mass to weigh particles
    float weightsum = 0.;
    for (int i = 0;i < MAX_PARTICLES;++i)
    {
        float dx = center.x - Particles[i].x;
        float dy = center.y - Particles[i].y;
        float sqrdistance = dx*dx + dy*dy;
        float weight = exp(-sqrdistance/(2*MOTION_STD_DEV))/sqrt(2*M_PI*MEASR_STD_DEV);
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
        for (int samplefinder = 0; samplefinder < MAX_PARTICLES; ++samplefinder)
        {
            samplesum += Particles[samplefinder].z;//weight
            if (samplesum >= randthreshold) //heavier particles are more likely to cause a threshold overflow
            {
                //copy location over --ie sample this particle
                newParticleSet[i].x = Particles[samplefinder].x;
                newParticleSet[i].y = Particles[samplefinder].y;
                newParticleSet[i].z = 1./MAX_PARTICLES;//new weight
            }
        }
    }
    //swap
    delete [] Particles;
    Particles = newParticleSet;    
}

Point2f PFilter::UpdateObjPositionFromHeavyParticles(Mat &mframe,Mat &mdisplayframe)
{
    //use heaviest particle as new object position
    float weight = 0.;
    int heaviest = -1;
    for (int i = 0;i < MAX_PARTICLES;++i)
    {
        if (Particles[i].z >= weight)
        {
            weight = Particles[i].z; heaviest = i;
        }
    }
    //new obj position
    if (heaviest != -1)
    {
        ObjPosition.x =  Particles[heaviest].x;
        ObjPosition.y =  Particles[heaviest].y;
        cout << "UpdateObjPositionFromHeavyParticles... heaviest weight=" << Particles[heaviest].z << endl;
        cout << "UpdateObjPositionFromHeavyParticles... " << ObjPosition << endl;
        circle(mdisplayframe,ObjPosition,10,Scalar(255,0,0),3);
    }
}

int PFilter::Run()
{
    vector<Point2f> trkpoints,nextpoints;
    vector<uchar> statuspts;
    CvCapture *g_capture = cvCreateFileCapture(FS_INPUT_VID_FILE);
    int framenum = 0;
    int maxframecount = (int)cvGetCaptureProperty(g_capture,CV_CAP_PROP_FRAME_COUNT );
    Size framesize = Size((int)cvGetCaptureProperty(g_capture,CV_CAP_PROP_FRAME_WIDTH),
                          (int)cvGetCaptureProperty(g_capture,CV_CAP_PROP_FRAME_HEIGHT));
    namedWindow("Results",CV_WINDOW_AUTOSIZE);
    while (framenum < 3)
    {
        cout << "framenum= " << framenum << endl;
        IplImage *pframe = cvQueryFrame(g_capture);
        if (!pframe) break;
        //

        mframe = Mat(pframe);
        resize(mframe,mframe,Size(),0.5,0.5);
        mframe.copyTo(mdisplayframe);
        gframe.upload(mframe);
        gpu::cvtColor(gframe,ggray,CV_RGB2GRAY);
        if (framenum == 0) ggray.copyTo(gprev);
        gpu::subtract(gprev,ggray,gdiff);
        Mat deKernel = getStructuringElement(MORPH_RECT,Size(5,5));
        gpu::morphologyEx(gdiff,gdiff,MORPH_OPEN,deKernel,gbuf1,gbuf2);
        if (framenum == 0) gdiff.copyTo(gdiffprev);
        //
        Rect trackingRect;
        if (framenum == 0)
        {
            //find track points for object and init partciles and object position
            trackingRect = GetInitialTrackingRect(mframe,mdisplayframe);
            GetObjTrackPointsByRect(mframe,mdisplayframe,trackingRect,trkpoints);
            InitializeParticlesAndObjPosition(trkpoints);
        }
        else
        {
            //use existing partciles and current object position to find new track points for object
            trackingRect = GetTrackingRectFromUpdatedObjPosition(mframe,mdisplayframe);
            GetObjTrackPointsByRect(mframe,mdisplayframe,trackingRect,trkpoints);
        }
        cout << "forward prediction..." << endl;
        ForwardPredictParticles();
        cout << "measurement step..." << endl;
        MeasureNewObjPoints(trkpoints,nextpoints,statuspts);
        cout << "weighting step..." << endl;
        float weightsum = WeighParticlesByNewObjPoints(trkpoints,nextpoints,statuspts);
        cout << "resampling step..." << endl;
        ResampleParticlesByWeight(weightsum);
        UpdateObjPositionFromHeavyParticles(mframe,mdisplayframe);
        //
        //display
        imshow("Results",mdisplayframe);
        //shift current copies of data as the previous copies for next iteration
        ggray.copyTo(gprev);
        gdiff.copyTo(gdiffprev);        
        framenum++;
        //        
        char c = cvWaitKey(5000);
        if (c == 27) break;
    }
    return 0;
}

