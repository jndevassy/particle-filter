#pragma once
#include <array>
#include <fstream>
#include <streambuf>
#include <iomanip>
#include <limits.h>
#include <opencv2/opencv.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>

using namespace std;
using namespace cv;

class CKClassifier
{
public:
	enum CFR_TYPE { SVM_TYPE=0, MLP_TYPE=1, KNN_TYPE=2 };
	enum FEATURE_TYPE { COLOR_ONLY = 0, TEXTURE_ONLY = 1, COLOR_AND_TEXTURE = 2, TEXTURE_BY_COLOR = 3, 
						COLOR_AND_LBP = 4, CASCADE = 5 };
	enum SAMPLE_LABEL { BACKGROUND_LABEL = 255, FOREGROUND_LABEL = 0, CONFLICT_LABEL = 127, UNKNOWN_LABEL = -1 };
	typedef struct 
	{
		cv::Mat Image;
		CKClassifier::SAMPLE_LABEL Label;
	} CKSample;
	bool useFastQuadMode;
	bool useColorHashmap;
	bool useDiagMode;
    CKClassifier(CKClassifier::CFR_TYPE cfrType,CKClassifier::FEATURE_TYPE featType);
	~CKClassifier();
	void TrainClassifier(std::string pathOnDisk, Mat &frame, 
		                 vector<Rect> &backRegions, vector<Rect> &foreRegions, vector<Rect> &conflictRegions);
	void LearnClassifier(std::string pathOnDisk, vector<CKClassifier::CKSample> &rgbsamples, void *preTrainedClassifier = nullptr);
	void RunClassifier(Mat& YUVAImgIn, Rect Area, Mat& MaskOut, Mat& MultiMaskOut);
	bool IsClassifierValid();

private:
	static const int TOTAL_COLORS = 16777216;
	static const int TOTAL_UNIFORM_PATTERNS = 59;
	static const int LBP_MAX_PATTERNS = 255;
	static int uniform_patterns[256];
	int LBP_NBRHOOD;
	float LBP_HIST_NORM;
	float COLOR_NORM;
	float DEFAULT_MASK_VALUE;
	int *pColorLookupTable;
	std::map<std::string,CKClassifier::CKSample> BackgTrainingSet;
	std::map<std::string,CKClassifier::CKSample> ForegTrainingSet;
	CFR_TYPE cfr_type;
	FEATURE_TYPE feature_type;
	Mat FMin, FMax, FRange;
	Mat mlp_layers;
	CvANN_MLP *pMLP;
	CvSVM *pSVM;
	int knn_nbors;
	CvKNearest *pKNN;
	//
	void Initialize(bool bfastquad, bool bcolortable, bool bdiagmode, 
                    CKClassifier::CFR_TYPE cfrType, CKClassifier::FEATURE_TYPE featType);
	void LogMessage(std::string filename, std::string message);
	void CreateTrainingSetMatrices(int height_noofsamples, Mat &OutFeatureMat, Mat &OutLabelMat);
	void AssignTrainingColorLookupValues(Vec3b bgr, CKClassifier::SAMPLE_LABEL Label, float maskValue,int *pcolorLookup);
	void AssignTrainingLabel(Mat &LabelMat,int sample_index, CKClassifier::SAMPLE_LABEL Label);
	void BuildAndTestFeatures(bool IsTrainingMode,int yrow,int xcol,Vec3b bgr,Mat &LbpChannel0,Mat &LbpChannel1,Mat &LbpChannel2,
							  Mat &FeatureMat,int* psample_index,Mat& LabelMat,CKClassifier::SAMPLE_LABEL &Label,
							  float* pcellresponse,int *pcolorLookup,bool &bSolvedbyLUT);
	void NormalizeFeatures(Mat &inFeatureMat,Mat &outFeatureNorm);
	void ExtractTrainingFeatures(const Mat& color_sample,Mat& FeatureMat,int* psample_index,
								 Mat& LabelMat,CKClassifier::SAMPLE_LABEL &Label,int *pcolorLookup);
	template <typename _Tp> static void lbp(const Mat& src, Mat& dst);
	template <typename _Tp> static void lbphistogram(const Mat& srclbp, Mat& lbphist);

};

