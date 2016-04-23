#include "TSegment.h"

using namespace std;
using namespace cv;

int TSegment::uniform_patterns[256] = 
{   //all uniform patterns between 0 and 255, bin# 58 for all non-uniform patterns
	0,1,2,3,4,58,5,6,7,58,58,58,8,58,9,10,11,58,58,58,58,58,58,58,12,58,58,58,13,58,
	14,15,16,58,58,58,58,58,58,58,58,58,58,58,58,58,58,58,17,58,58,58,58,58,58,58,18,
	58,58,58,19,58,20,21,22,58,58,58,58,58,58,58,58,58,58,58,58,58,58,58,58,58,58,58,
	58,58,58,58,58,58,58,58,58,58,58,58,23,58,58,58,58,58,58,58,58,58,58,58,58,58,
	58,58,24,58,58,58,58,58,58,58,25,58,58,58,26,58,27,28,29,30,58,31,58,58,58,32,58,
	58,58,58,58,58,58,33,58,58,58,58,58,58,58,58,58,58,58,58,58,58,58,34,58,58,58,58,
	58,58,58,58,58,58,58,58,58,58,58,58,58,58,58,58,58,58,58,58,58,58,58,58,58,58,
	58,35,36,37,58,38,58,58,58,39,58,58,58,58,58,58,58,40,58,58,58,58,58,58,58,58,58,
	58,58,58,58,58,58,41,42,43,58,44,58,58,58,45,58,58,58,58,58,58,58,46,47,48,58,49,
	58,58,58,50,51,52,58,53,54,55,56,57
};

void TSegment::Initialize(bool bfastquad, bool bcolortable, bool bdiagmode,
                              TSegment::CFR_TYPE cfrType, TSegment::FEATURE_TYPE featType)
{
	useFastQuadMode = bfastquad;
	useColorHashmap = bcolortable;
	useDiagMode = bdiagmode;
	LBP_NBRHOOD = 1;
	LBP_HIST_NORM = (LBP_NBRHOOD*2. + 1.)*(LBP_NBRHOOD*2. + 1.);
	COLOR_NORM = 255.;
	DEFAULT_MASK_VALUE = 0.5;
	pColorLookupTable = nullptr;
	cfr_type = cfrType;
	feature_type = featType;
	mlp_layers = Mat(4, 1, CV_32SC1);
	pMLP = nullptr;
	pSVM = nullptr;
	knn_nbors = 31;
	pKNN = nullptr;
}

TSegment::TSegment(TSegment::CFR_TYPE cfrType,TSegment::FEATURE_TYPE featType)
{
	Initialize(true,true,false,cfrType,featType);
}

TSegment::~TSegment()
{
}

void TSegment::LogMessage(std::string filename, std::string message)
{
    time_t rawtime;
    time(&rawtime);
	FILE *fp = fopen(filename.c_str(), "a");
	fprintf(fp, "%s", ctime(&rawtime));
	fprintf(fp, " : ");
	fprintf(fp, "%s", message.c_str());
	fflush(fp);
	fclose(fp);
}

void TSegment::LoadPretrainedModel(std::string pathOnDisk)
{
	//pre-trained model deserialization from disk
	ostringstream classfrpathname;
	classfrpathname << pathOnDisk << "//" << "tseg_model.xml";
	void *pclassfr;
	if (cfr_type == TSegment::MLP_TYPE)
	{
		CvANN_MLP *pMLP_temp = new CvANN_MLP();
		pMLP_temp->load(classfrpathname.str().c_str(), "mlp");
		pclassfr = pMLP_temp;
	}
	else if (cfr_type == TSegment::SVM_TYPE)
	{
		CvSVM *pSVM_temp = new CvSVM();
		pSVM_temp->load(classfrpathname.str().c_str(), "svm");
		pclassfr = pSVM_temp;
	}
	else if (cfr_type == TSegment::KNN_TYPE)
	{
		CvKNearest *pKNN_temp = new CvKNearest();
		pKNN_temp->load(classfrpathname.str().c_str(), "knn");
		pclassfr = pKNN_temp;
	}
	vector<TSegment::CKSample> samples;
	TSegment::LearnClassifier(pathOnDisk,samples,pclassfr);
}

void TSegment::TrainClassifier(std::string pathOnDisk,Mat &frame,
							   vector<Rect> &backRegions,vector<Rect> &foreRegions,vector<Rect> &conflictRegions)
{
	vector<TSegment::CKSample> samples;
	for(std::vector<Rect>::iterator iregion = backRegions.begin(); iregion != backRegions.end(); ++iregion) 
	{
		TSegment::CKSample sample;
		Rect region = (*iregion);
		sample.Image = frame(region);
		sample.Label = TSegment::BACKGROUND_LABEL;
		samples.push_back(sample);
	}
	for(std::vector<Rect>::iterator iregion = foreRegions.begin(); iregion != foreRegions.end(); ++iregion) 
	{
		TSegment::CKSample sample;
		Rect region = (*iregion);
		sample.Image = frame(region);
		sample.Label = TSegment::FOREGROUND_LABEL;
		samples.push_back(sample);
	}
	for(std::vector<Rect>::iterator iregion = conflictRegions.begin(); iregion != conflictRegions.end(); ++iregion) 
	{
		TSegment::CKSample sample;
		Rect region = (*iregion);
		sample.Image = frame(region);
		sample.Label = TSegment::CONFLICT_LABEL;
		samples.push_back(sample);
	}
	TSegment::LearnClassifier(pathOnDisk,samples,nullptr);
	samples.clear();
}

void TSegment::LearnClassifier(std::string pathOnDisk,vector<TSegment::CKSample> &rgbsamples,void *preTrainedClassifier)
{
	CvANN_MLP *pMLP_temp;
	CvSVM *pSVM_temp;
	CvKNearest *pKNN_temp;

	if (cfr_type == TSegment::MLP_TYPE)
		pMLP_temp = new CvANN_MLP();
	else if (cfr_type == TSegment::SVM_TYPE)
		pSVM_temp = new CvSVM();
	else if (cfr_type == TSegment::KNN_TYPE)
		pKNN_temp = new CvKNearest();

	int *pcolorLUT_temp = new int[TOTAL_COLORS];
	for (unsigned int bval = 0;bval <= 255;bval++)
	{
		for (unsigned int gval = 0;gval <= 255;gval++)
		{
			for (unsigned int rval = 0;rval <= 255;rval++)
			{
				unsigned int colormapkey = (bval << 16) | (gval << 8) | rval;
				pcolorLUT_temp[colormapkey] = (int)SAMPLE_LABEL::UNKNOWN_LABEL;
			}
		}
	}

	//calculate trainingset matrice sizes
	int height_noofsamples = 0;
	for(std::vector<CKSample>::iterator isample = rgbsamples.begin(); isample != rgbsamples.end(); ++isample) 
	{
		CKSample sample = (*isample);
		int rows = sample.Image.rows;
		int cols = sample.Image.cols;
		int texture_rows = (rows -2 -2*LBP_NBRHOOD);
		texture_rows = texture_rows < 0 ? 0 : texture_rows;
		int texture_cols = (cols -2 -2*LBP_NBRHOOD);
		texture_cols = texture_cols < 0 ? 0 : texture_cols;
		if (feature_type == TSegment::COLOR_ONLY)
		{
			height_noofsamples += rows * cols;
		} 
		else if (feature_type == TSegment::TEXTURE_ONLY || 
				 feature_type == TSegment::COLOR_AND_TEXTURE ||
				 feature_type == TSegment::TEXTURE_BY_COLOR ||
				 feature_type == TSegment::COLOR_AND_LBP)
		{
			height_noofsamples += texture_rows * texture_cols;
		}
	}
	Mat FeatureMat;
	Mat LabelMat;
	CreateTrainingSetMatrices(height_noofsamples,FeatureMat,LabelMat);
    cout << "FeatureMat size=" << FeatureMat.size() << " LabelMat size=" << LabelMat.size() << endl;

	//init counter for training set samples
	int height_index = -1;
	for(std::vector<CKSample>::iterator isample = rgbsamples.begin(); isample != rgbsamples.end(); ++isample) 
	{
		CKSample sample = (*isample);
		ExtractTrainingFeatures(sample.Image,FeatureMat,&height_index,LabelMat,sample.Label,pcolorLUT_temp);
        cout << ((sample.Label==BACKGROUND_LABEL) ?"bgnd" :"fgnd") << " sample patch size=" << sample.Image.size()
             << " height_index=" << height_index << endl;
	}
	
	if (preTrainedClassifier == nullptr)
	{
		//we are training a new MLP; normalize samples, train and serialize this new MLP
		/*Mat FeatureNorm;
		NormalizeFeatures(FeatureMat,FeatureNorm);*/
        Mat FeatureNorm = FeatureMat;
		//randomly shuffle the tranining feature vector rows
		vector <int> randomRows;
		for (int rowval = 0; rowval < FeatureNorm.rows; rowval++) 
			randomRows.push_back(rowval);
		cv::randShuffle(randomRows);
		Mat FeatureNormShuffled = Mat::zeros(FeatureNorm.rows,FeatureNorm.cols,FeatureNorm.type());
		Mat LabelShuffled = Mat::zeros(LabelMat.rows,LabelMat.cols,LabelMat.type());
		for (int rowval = 0; rowval < randomRows.size(); rowval++) 
		{
			FeatureNorm.row(rowval).copyTo(FeatureNormShuffled.row(randomRows[rowval]));
			LabelMat.row(rowval).copyTo(LabelShuffled.row(randomRows[rowval]));
		}
		//serializer file
		ostringstream classfrpathname;
		classfrpathname << pathOnDisk << "//" << "tseg_model.xml";
		cv::FileStorage fs(classfrpathname.str().c_str(), cv::FileStorage::WRITE);
		//train classifier
        cout << "training classifier..." << endl;
		if (cfr_type == TSegment::MLP_TYPE)
		{
			CvANN_MLP_TrainParams mlp_params;
			CvTermCriteria mlp_termcriteria;
			mlp_termcriteria.max_iter = 100;
			mlp_termcriteria.epsilon = 0.00001f;
			mlp_termcriteria.type = CV_TERMCRIT_ITER | CV_TERMCRIT_EPS;
			mlp_params.term_crit = mlp_termcriteria;
			mlp_params.train_method = CvANN_MLP_TrainParams::RPROP;
			mlp_params.bp_dw_scale = 0.05f;
			mlp_params.bp_moment_scale = 0.05f;
			mlp_params.rp_dw0 = 0.1f;
			mlp_params.rp_dw_plus = 1.2f;
			mlp_params.rp_dw_minus = 0.5f;
			mlp_params.rp_dw_max = 50.0f;
			mlp_params.rp_dw_min = 1e-6f;
			pMLP_temp->create(mlp_layers,CvANN_MLP::SIGMOID_SYM);
			pMLP_temp->train(FeatureNormShuffled,LabelShuffled,Mat(),Mat(),mlp_params);
			//
			pMLP_temp->write(*fs, "mlp");
		}
		else if (cfr_type == TSegment::SVM_TYPE)
		{
			CvSVMParams params;
			params.svm_type    = CvSVM::C_SVC;
			params.kernel_type = CvSVM::RBF;
			params.term_crit   = cvTermCriteria(CV_TERMCRIT_ITER, 100, 1e-6);
			pSVM_temp->train(FeatureNormShuffled, LabelShuffled, Mat(), Mat(), params);
			pSVM_temp->write(*fs, "svm");
		}		 
		else if (cfr_type == TSegment::KNN_TYPE)
		{
			pKNN_temp->train(FeatureNormShuffled,LabelShuffled,Mat(),false,knn_nbors,false);
			pKNN_temp->write(*fs, "knn");
		}
	}

	//swap in new colorLUT and MLP; if a pre-trained MLP has been passed in then swap in that one instead
	try
	{
		if (pColorLookupTable != nullptr) 
		{
			try { delete [] pColorLookupTable; } catch (...) { }
		}
		pColorLookupTable = pcolorLUT_temp;
		//
		if (cfr_type == TSegment::MLP_TYPE)
		{
			if (pMLP != nullptr) 
			{
				try {
					pMLP->clear();
					delete pMLP; } catch (...) { }
			}
			if (preTrainedClassifier == nullptr)
			{
				//we trained a new one, use that
				pMLP = pMLP_temp;
			}
			else
			{
				//a pre-trained one was passed in, use that
				pMLP = (CvANN_MLP*)preTrainedClassifier;
			}
		}
		else if (cfr_type == TSegment::SVM_TYPE)
		{
			if (pSVM != nullptr) 
			{
				try {
					pSVM->clear();
					delete pSVM; } catch (...) { }
			}
			if (preTrainedClassifier == nullptr)
			{
				//we trained a new one, use that
				pSVM = pSVM_temp;
			}
			else
			{
				//a pre-trained one was passed in, use that
				pSVM = (CvSVM*)preTrainedClassifier;
			}
		}
		else if (cfr_type == TSegment::KNN_TYPE)
		{
			if (pKNN != nullptr)
			{
				try {
					pKNN->clear();
					delete pKNN; } catch (...) { }
			}
			if (preTrainedClassifier == nullptr)
			{
				//we trained a new one, use that
				pKNN = pKNN_temp;
			}
			else
			{
				//a pre-trained one was passed in, use that
				pKNN = (CvKNearest*)preTrainedClassifier;
			}
		}
	}
	catch (std::exception &e)
	{
		cout << "train new classifier error" << endl;
	}
	cout << "trained new classifier" << endl;
}

void TSegment::CreateTrainingSetMatrices(int height_noofsamples, Mat &OutFeatureMat, Mat &OutLabelMat)
{
	//create trainingset matrices
	if (feature_type == TSegment::COLOR_ONLY)
	{
		if (TSegment::cfr_type == TSegment::MLP_TYPE)
		{
			mlp_layers.row(0) = cv::Scalar(3);
			mlp_layers.row(1) = cv::Scalar(10);
			mlp_layers.row(2) = cv::Scalar(10);
			mlp_layers.row(3) = cv::Scalar(3);
			OutLabelMat = Mat::zeros(height_noofsamples,3,CV_32FC1);
		}
		else
		{
			OutLabelMat = Mat::zeros(height_noofsamples,1,CV_32FC1);
		}
		OutFeatureMat = Mat::zeros(height_noofsamples,3,CV_32FC1); 
	} 
	else if (feature_type == TSegment::TEXTURE_ONLY)
	{
		//texture only features
		if (TSegment::cfr_type == TSegment::MLP_TYPE)
		{
			mlp_layers.row(0) = cv::Scalar(TSegment::TOTAL_UNIFORM_PATTERNS);
			mlp_layers.row(1) = cv::Scalar(10);
			mlp_layers.row(2) = cv::Scalar(10);
			mlp_layers.row(3) = cv::Scalar(3);
			OutLabelMat = Mat::zeros(height_noofsamples,3,CV_32FC1);
		}
		else
		{
			OutLabelMat = Mat::zeros(height_noofsamples,1,CV_32FC1);
		}
		OutFeatureMat = Mat::zeros(height_noofsamples,TSegment::TOTAL_UNIFORM_PATTERNS,CV_32FC1);
	}
	else if (feature_type == TSegment::COLOR_AND_TEXTURE)
	{
		//train on BOTH color + texture features
		if (TSegment::cfr_type == TSegment::MLP_TYPE)
		{
			mlp_layers.row(0) = cv::Scalar(3+TSegment::TOTAL_UNIFORM_PATTERNS);
			mlp_layers.row(1) = cv::Scalar(10);
			mlp_layers.row(2) = cv::Scalar(10);
			mlp_layers.row(3) = cv::Scalar(3);
			OutLabelMat = Mat::zeros(height_noofsamples,3,CV_32FC1);
		}
		else
		{
			OutLabelMat = Mat::zeros(height_noofsamples,1,CV_32FC1);
		}
		OutFeatureMat = Mat::zeros(height_noofsamples,3+TSegment::TOTAL_UNIFORM_PATTERNS,CV_32FC1);
	}
	else if (feature_type == TSegment::TEXTURE_BY_COLOR)
	{
		//train on texture features for each color channel and concat them
		if (TSegment::cfr_type == TSegment::MLP_TYPE)
		{
			mlp_layers.row(0) = cv::Scalar(3*TSegment::TOTAL_UNIFORM_PATTERNS);
			mlp_layers.row(1) = cv::Scalar(10);
			mlp_layers.row(2) = cv::Scalar(10);
			mlp_layers.row(3) = cv::Scalar(3);
			OutLabelMat = Mat::zeros(height_noofsamples,3,CV_32FC1);
		}
		else
		{
			OutLabelMat = Mat::zeros(height_noofsamples,1,CV_32FC1);
		}
		OutFeatureMat = Mat::zeros(height_noofsamples,3*TSegment::TOTAL_UNIFORM_PATTERNS,CV_32FC1);
	}
	else if (feature_type == TSegment::COLOR_AND_LBP)
	{
		if (TSegment::cfr_type == TSegment::MLP_TYPE)
		{
			mlp_layers.row(0) = cv::Scalar(3+1);
			mlp_layers.row(1) = cv::Scalar(10);
			mlp_layers.row(2) = cv::Scalar(10);
			mlp_layers.row(3) = cv::Scalar(3);
			OutLabelMat = Mat::zeros(height_noofsamples,3,CV_32FC1);
		}
		else
		{
			OutLabelMat = Mat::zeros(height_noofsamples,1,CV_32FC1);
		}
		OutFeatureMat = Mat::zeros(height_noofsamples,3+1,CV_32FC1);
	}
}

void TSegment::AssignTrainingColorLookupValues(Vec3b bgr, TSegment::SAMPLE_LABEL Label, float maskValue,int *pcolorLookup)
{
	//loop for a cube around this color in the colorspace
	unsigned int b = bgr[0]; unsigned int bstart = MAX(0,b-2); unsigned int bend = MIN(255,b+2);
	unsigned int g = bgr[1]; unsigned int gstart = MAX(0,g-2); unsigned int gend = MIN(255,g+2);
	unsigned int r = bgr[2]; unsigned int rstart = MAX(0,r-2); unsigned int rend = MIN(255,r+2);
	for (unsigned int bval = bstart;bval <= bend;bval++)
	{
		for (unsigned int gval = gstart;gval <= gend;gval++)
		{
			for (unsigned int rval = rstart;rval <= rend;rval++)
			{
				unsigned int colormapkey = (bval << 16) | (gval << 8) | rval;
				int labelVal = pcolorLookup[colormapkey];
				if (labelVal != (int)SAMPLE_LABEL::UNKNOWN_LABEL)
				{
					//entry found
					if (labelVal == (int)SAMPLE_LABEL::CONFLICT_LABEL)
					{
						//nothing to do; label already marked as conflicted
					}
					else
					{
						//check if the label is switching values
						if (labelVal == (int)SAMPLE_LABEL::FOREGROUND_LABEL && Label == SAMPLE_LABEL::BACKGROUND_LABEL ||
							labelVal == (int)SAMPLE_LABEL::BACKGROUND_LABEL && Label == SAMPLE_LABEL::FOREGROUND_LABEL)
						{
							//mark the value as a conflict and use default mask value
							pcolorLookup[colormapkey] = (int)SAMPLE_LABEL::CONFLICT_LABEL;
						}
						else
						{
							//nothing to do; label remains the same
						}
					}
				}
				else
				{
					//not found; make an entry
					if (Label == TSegment::SAMPLE_LABEL::BACKGROUND_LABEL)
						pcolorLookup[colormapkey] = (int)SAMPLE_LABEL::BACKGROUND_LABEL;
					else if (Label == TSegment::SAMPLE_LABEL::FOREGROUND_LABEL)
						pcolorLookup[colormapkey] = (int)SAMPLE_LABEL::FOREGROUND_LABEL;
				}
			}
		}
	}
}

void TSegment::AssignTrainingLabel(Mat &LabelMat,int sample_index, TSegment::SAMPLE_LABEL Label)
{
	if (TSegment::cfr_type == TSegment::MLP_TYPE)
	{
		if (Label == TSegment::BACKGROUND_LABEL)
		{
			LabelMat.at<float>(sample_index,0) = 1;
			LabelMat.at<float>(sample_index,1) = 0;
			LabelMat.at<float>(sample_index,2) = 0;
		}
		else if (Label == TSegment::FOREGROUND_LABEL)
		{
			LabelMat.at<float>(sample_index,0) = 0;
			LabelMat.at<float>(sample_index,1) = 1;
			LabelMat.at<float>(sample_index,2) = 0;
		}
		else if (Label == TSegment::CONFLICT_LABEL)
		{
			LabelMat.at<float>(sample_index,0) = 0;
			LabelMat.at<float>(sample_index,1) = 0;
			LabelMat.at<float>(sample_index,2) = 1;
		}
	}
	else
	{
		if (Label == TSegment::BACKGROUND_LABEL)
		{
			LabelMat.at<float>(sample_index,0) = 1;
		}
		else if (Label == TSegment::FOREGROUND_LABEL)
		{
			LabelMat.at<float>(sample_index,0) = 0;
		}
		else if (Label == TSegment::CONFLICT_LABEL)
		{
			LabelMat.at<float>(sample_index,0) = 0.5;
		}
	}
}

void TSegment::BuildAndTestFeatures(bool IsTrainingMode,int yrow,int xcol,Vec3b bgr,Mat &LbpChannel0,Mat &LbpChannel1,Mat &LbpChannel2,
										Mat &FeatureMat,int* psample_index,Mat& LabelMat,TSegment::SAMPLE_LABEL &Label,
										float* pcellresponse,int *pcolorLookup,bool &bSolvedbyLUT)
{
	int ymin = yrow-LBP_NBRHOOD;
	if (ymin < 0) 
		if (IsTrainingMode) return;
		else ymin = 0;
	int ymax = yrow+LBP_NBRHOOD+1;
	if (ymax > LbpChannel0.rows) 
		if (IsTrainingMode) return;
		else ymax = LbpChannel0.rows;
	Range rowRange(ymin,ymax);
	//
	int xmin = xcol-LBP_NBRHOOD;
	if (xmin < 0) 
		if (IsTrainingMode) return;
		else xmin = 0;
	int xmax = xcol+LBP_NBRHOOD+1;
	if (xmax > LbpChannel0.cols) 
		if (IsTrainingMode) return;
		else xmax = LbpChannel0.cols;
	Range colRange(xmin,xmax);
	//
	bool memoizeClassifierResult = false;
	unsigned int colormapkey = (bgr[0] << 16) | (bgr[1] << 8) | bgr[2];
	Mat lbprange;
	Mat HistFeatures, ScaledHistFeatures;
	int currentSampleIndex = -1;
	if (IsTrainingMode)
	{
		(*psample_index)++;
		currentSampleIndex = (*psample_index);
		float trainingMaskValue = TSegment::DEFAULT_MASK_VALUE; //default mask value as a placeholder
		if (Label == TSegment::SAMPLE_LABEL::BACKGROUND_LABEL) trainingMaskValue = 1.;
		else if (Label == TSegment::SAMPLE_LABEL::FOREGROUND_LABEL) trainingMaskValue = 0.;
		AssignTrainingColorLookupValues(bgr,Label,trainingMaskValue,pcolorLookup);
		AssignTrainingLabel(LabelMat,currentSampleIndex,Label);
	}
	else
	{
		(*psample_index) = 0;
		currentSampleIndex = (*psample_index);
		if (feature_type == TSegment::COLOR_ONLY)
		{
			FeatureMat = Mat::zeros(1,3,CV_32FC1);
		}
		else if (feature_type == TSegment::TEXTURE_ONLY)
		{
			FeatureMat = Mat::zeros(1,TSegment::TOTAL_UNIFORM_PATTERNS,CV_32FC1);
		}
		else if (feature_type == TSegment::COLOR_AND_TEXTURE)
		{
			FeatureMat = Mat::zeros(1,3+TSegment::TOTAL_UNIFORM_PATTERNS,CV_32FC1);
		}
		else if (feature_type == TSegment::TEXTURE_BY_COLOR)
		{
			FeatureMat = Mat::zeros(1,3*TSegment::TOTAL_UNIFORM_PATTERNS,CV_32FC1);
		}
		else if (feature_type == TSegment::COLOR_AND_LBP)
		{
			FeatureMat = Mat::zeros(1,3+1,CV_32FC1);
		}
		if (TSegment::cfr_type == TSegment::MLP_TYPE) 
		{
			LabelMat = Mat::zeros(1,3,CV_32FC1);
		}
		else 
		{
			LabelMat = Mat::zeros(1,1,CV_32FC1);
		}
		//
		//color lookup and exit early without using classifier if possible
		if (useColorHashmap)
		{
			int labelVal = pcolorLookup[colormapkey];
			if (labelVal != (int)SAMPLE_LABEL::UNKNOWN_LABEL)
			{
				//color entry found use what was mapped or memoized
				if (labelVal != (int)SAMPLE_LABEL::CONFLICT_LABEL)
				{
					//not conflict label, use what was mapped
					float maskValue = ((float)labelVal)/255.;
					(*pcellresponse) = maskValue;
					LabelMat.at<float>(0,0) = maskValue;
					if ((*pcellresponse) >= 0.6) 
						Label = TSegment::SAMPLE_LABEL::BACKGROUND_LABEL;
					else if ((*pcellresponse) <= 0.4)
						Label = TSegment::SAMPLE_LABEL::FOREGROUND_LABEL;
					else
						Label = TSegment::SAMPLE_LABEL::CONFLICT_LABEL;
					bSolvedbyLUT = true;
					return;		
				}
				else
				{
					bSolvedbyLUT = false;
					//conflict label found; use classifier
					memoizeClassifierResult = false;
				}
			}
			else
			{
				bSolvedbyLUT = false;
				//uninitialized entry found; use classifier
				memoizeClassifierResult = true;
			}
		}//if use of colorhashmap enabled
	}
	//
	if (feature_type == TSegment::COLOR_ONLY) //color only
	{
		FeatureMat.at<float>(currentSampleIndex,0) = ((float)bgr[0])/COLOR_NORM;
		FeatureMat.at<float>(currentSampleIndex,1) = ((float)bgr[1])/COLOR_NORM;
		FeatureMat.at<float>(currentSampleIndex,2) = ((float)bgr[2])/COLOR_NORM;
	}
	else if (feature_type == TSegment::TEXTURE_ONLY)
	{
		lbprange = LbpChannel0(rowRange,colRange);	
		lbphistogram<uchar>(lbprange,HistFeatures);
		HistFeatures.convertTo(ScaledHistFeatures,CV_32FC1,1.0/LBP_HIST_NORM);
		Mat section = FeatureMat.row(currentSampleIndex);
		ScaledHistFeatures.row(0).copyTo(section);
	}
	else if (feature_type == TSegment::COLOR_AND_TEXTURE)
	{
		FeatureMat.at<float>(currentSampleIndex,0) = ((float)bgr[0])/COLOR_NORM;
		FeatureMat.at<float>(currentSampleIndex,1) = ((float)bgr[1])/COLOR_NORM;
		FeatureMat.at<float>(currentSampleIndex,2) = ((float)bgr[2])/COLOR_NORM;
		lbprange = LbpChannel0(rowRange,colRange);	
		lbphistogram<uchar>(lbprange,HistFeatures);
		HistFeatures.convertTo(ScaledHistFeatures,CV_32FC1,1.0/LBP_HIST_NORM);
		Mat section = FeatureMat.colRange(4,3+TSegment::TOTAL_UNIFORM_PATTERNS).row(currentSampleIndex);
		ScaledHistFeatures.row(0).copyTo(section);
	}
	else if (feature_type == TSegment::TEXTURE_BY_COLOR)
	{
		//channel 0
		lbprange = LbpChannel0(rowRange,colRange);
		lbphistogram<uchar>(lbprange,HistFeatures);
		HistFeatures.convertTo(ScaledHistFeatures,CV_32FC1,1.0/LBP_HIST_NORM,bgr[0]/COLOR_NORM);
		Mat section1 = FeatureMat.colRange(0,TSegment::TOTAL_UNIFORM_PATTERNS).row(currentSampleIndex);
		ScaledHistFeatures.row(0).copyTo(section1);
		//channel G
		lbprange = LbpChannel1(rowRange,colRange);
		lbphistogram<uchar>(lbprange,HistFeatures);
		HistFeatures.convertTo(ScaledHistFeatures,CV_32FC1,1.0/LBP_HIST_NORM,bgr[1]/COLOR_NORM);
		Mat section2 = FeatureMat.colRange(TSegment::TOTAL_UNIFORM_PATTERNS,
										   2*TSegment::TOTAL_UNIFORM_PATTERNS).row(currentSampleIndex);
		ScaledHistFeatures.row(0).copyTo(section2);
		//channel R
		lbprange = LbpChannel2(rowRange,colRange);
		lbphistogram<uchar>(lbprange,HistFeatures);
		HistFeatures.convertTo(ScaledHistFeatures,CV_32FC1,1.0/LBP_HIST_NORM,bgr[2]/COLOR_NORM);
		Mat section3 = FeatureMat.colRange(2*TSegment::TOTAL_UNIFORM_PATTERNS,
										   3*TSegment::TOTAL_UNIFORM_PATTERNS).row(currentSampleIndex);
		ScaledHistFeatures.row(0).copyTo(section3);
	}
	else if (feature_type == TSegment::COLOR_AND_LBP)
	{
		FeatureMat.at<float>(currentSampleIndex,0) = ((float)bgr[0])/COLOR_NORM;
		FeatureMat.at<float>(currentSampleIndex,1) = ((float)bgr[1])/COLOR_NORM;
		FeatureMat.at<float>(currentSampleIndex,2) = ((float)bgr[2])/COLOR_NORM;
		lbprange = LbpChannel0(rowRange,colRange);	
		lbphistogram<uchar>(lbprange,HistFeatures);
		int threshold = 2;
		unsigned int histpattern = 0;
		int bitcount = -1;
		for (unsigned int i = 0; i < TSegment::TOTAL_UNIFORM_PATTERNS; i += 8)
		{
			bitcount++;
			int cumbincount = 0;
			for (unsigned int j = i; j < i + 8; j++)
				if (HistFeatures.at<int>(0,j) > 0) ++cumbincount;
			if (cumbincount > threshold) histpattern = (histpattern << bitcount) | 0x01;
		}
		float patternval = (float)histpattern/(float)LBP_MAX_PATTERNS;
		FeatureMat.at<float>(currentSampleIndex,3) = patternval;
	}
	//
	if (!IsTrainingMode)
	{
		//feature norm
		/*Mat TestNorm = Mat::zeros(FeatureMat.rows, FeatureMat.cols, CV_32FC1);
		TestNorm = FeatureMat - cv::repeat(FMin,FeatureMat.rows,1);
		TestNorm = TestNorm / (cv::repeat(FRange,FeatureMat.rows,1));*/
        Mat TestNorm = FeatureMat;
		//predict 
		if (cfr_type == TSegment::MLP_TYPE)
		{
			pMLP->predict(TestNorm,LabelMat);
			(*pcellresponse) = LabelMat.at<float>(0,0);
		}
		else if (cfr_type == TSegment::SVM_TYPE || cfr_type == TSegment::KNN_TYPE)
		{
			if (cfr_type == TSegment::SVM_TYPE) (*pcellresponse) = pSVM->predict(TestNorm);
			if (cfr_type == TSegment::KNN_TYPE) (*pcellresponse) = pKNN->find_nearest(TestNorm,knn_nbors);
			LabelMat.at<float>(0,0) = (*pcellresponse);
		}
		if ((*pcellresponse) >= 0.6) 
			Label = TSegment::SAMPLE_LABEL::BACKGROUND_LABEL;
		else if ((*pcellresponse) <= 0.4)
			Label = TSegment::SAMPLE_LABEL::FOREGROUND_LABEL;
		else
			Label = TSegment::SAMPLE_LABEL::CONFLICT_LABEL;
		if (useColorHashmap && memoizeClassifierResult)
		{
			//memoize the result using the combined key for quick retrieval next time
			try
			{
				int predictedLabelVal = (int)((*pcellresponse) * 255.);
				pcolorLookup[colormapkey] = predictedLabelVal;
			}
			catch (std::exception &e)
			{
				cout << "memoize error" << endl;
			}
		}
	}
}

void TSegment::NormalizeFeatures(Mat &inFeatureMat,Mat &outFeatureNorm)
{
	//feature normalization
	FMin = Mat::zeros(1,inFeatureMat.cols,CV_32FC1);
	FMax = Mat::zeros(1,inFeatureMat.cols,CV_32FC1);
	FRange = Mat::zeros(1,inFeatureMat.cols,CV_32FC1);
	outFeatureNorm = Mat::zeros(inFeatureMat.rows,inFeatureMat.cols,CV_32FC1);
	cv::reduce(inFeatureMat,FMin,0,CV_REDUCE_MIN);
	cv::reduce(inFeatureMat,FMax,0,CV_REDUCE_MAX);
	FRange = FMax - FMin;
	outFeatureNorm = inFeatureMat - cv::repeat(FMin,inFeatureMat.rows,1);
	outFeatureNorm = outFeatureNorm / (cv::repeat(FRange,inFeatureMat.rows,1));
}

void TSegment::ExtractTrainingFeatures(const Mat& color_sample,Mat& FeatureMat,int* psample_index,
								   Mat& LabelMat,TSegment::SAMPLE_LABEL &Label,int *pcolorLookup)
{
	vector<Mat> channels;
	Mat LbpImage, LbpChannel1, LbpChannel2;
	cv::split(color_sample,channels);
	//
	if (feature_type == TSegment::COLOR_ONLY || 
		feature_type == TSegment::TEXTURE_ONLY || 
		feature_type == TSegment::COLOR_AND_TEXTURE ||
		feature_type == TSegment::COLOR_AND_LBP)
	{
		lbp<uchar>(channels[0],LbpImage);
	}
	else if (feature_type == TSegment::TEXTURE_BY_COLOR)
	{
		lbp<uchar>(channels[0],LbpImage);
		lbp<uchar>(channels[1],LbpChannel1);
		lbp<uchar>(channels[2],LbpChannel2);
	}
	//
	for(int yrow=0;yrow<color_sample.rows;yrow++) 
	{
		for(int xcol=0;xcol<color_sample.cols;xcol++)
		{	
			Vec3b bgr = color_sample.at<Vec3b>(yrow,xcol);
			float cellresponse = 0;
			bool bSolvedbyLUT;
			BuildAndTestFeatures(true,yrow,xcol,bgr,LbpImage,LbpChannel1,LbpChannel2,
				FeatureMat,psample_index,LabelMat,Label,&cellresponse,pcolorLookup,bSolvedbyLUT);
		}
	}
}

template <typename _Tp> void TSegment::lbp(const Mat& src, Mat& dst) 
{
	//row-y-i-height for point(y,x)
	dst = Mat::zeros(src.rows-2, src.cols-2, CV_8UC1);
	for(int i=1;i<src.rows-1;i++) {
		for(int j=1;j<src.cols-1;j++) {
			_Tp center = src.at<_Tp>(i,j);
			unsigned char code = 0;
			code |= (src.at<_Tp>(i-1,j-1) > center) << 7;
			code |= (src.at<_Tp>(i-1,j) > center) << 6;
			code |= (src.at<_Tp>(i-1,j+1) > center) << 5;
			code |= (src.at<_Tp>(i,j+1) > center) << 4;
			code |= (src.at<_Tp>(i+1,j+1) > center) << 3;
			code |= (src.at<_Tp>(i+1,j) > center) << 2;
			code |= (src.at<_Tp>(i+1,j-1) > center) << 1;
			code |= (src.at<_Tp>(i,j-1) > center) << 0;
			dst.at<unsigned char>(i-1,j-1) = code;
		}
	}
}

template <typename _Tp> void TSegment::lbphistogram(const Mat& srclbp, Mat& lbphist) 
{
	//row-y-i-height for point(y,x)
	lbphist = Mat::zeros(1, TSegment::TOTAL_UNIFORM_PATTERNS, CV_32SC1);
	for(int i = 0; i < srclbp.rows; i++) {
		for(int j = 0; j < srclbp.cols; j++) {
			int bin_pattern = srclbp.at<_Tp>(i,j);
			int uniform_bin_pattern = uniform_patterns[bin_pattern];
			lbphist.at<int>(0,uniform_bin_pattern) += 1;
		}
	}
}

void TSegment::RunClassifier(Mat& YUVAImgIn, Rect Area, Mat& MaskOut, Mat& MultiMaskOut)
{
	if ((cfr_type == TSegment::MLP_TYPE) && pMLP == nullptr ||
		(cfr_type == TSegment::SVM_TYPE) && pSVM == nullptr ||
		(cfr_type == TSegment::KNN_TYPE) && pKNN == nullptr ||
		pColorLookupTable == nullptr)
		return;
	try
	{
		Mat YUVAArea = YUVAImgIn(Area);
		Size runsize = YUVAArea.size();
		if (useFastQuadMode) runsize = Size(ceil(YUVAArea.cols/2.0),ceil(YUVAArea.rows/2.0));
		vector<Mat> channels;
		Mat GrayLBP, LbpChannel1, LbpChannel2;;
		Mat ResponseMask = Mat::zeros(runsize,CV_32FC1);
		Mat MultiChannelMask = Mat::zeros(runsize,CV_32FC3);
		//
		std::ostringstream logmessage;
		cv::split(YUVAArea,channels);
		//
		if (feature_type == TSegment::COLOR_ONLY)
		{
		}
		else if (feature_type == TSegment::TEXTURE_ONLY || 
				 feature_type == TSegment::COLOR_AND_TEXTURE ||
				 feature_type == TSegment::COLOR_AND_LBP)
		{
			lbp<uchar>(channels[0],GrayLBP);
		}
		else if (feature_type == TSegment::TEXTURE_BY_COLOR)
		{
			lbp<uchar>(channels[0],GrayLBP);
			lbp<uchar>(channels[1],LbpChannel1);
			lbp<uchar>(channels[2],LbpChannel2);
		}
		//
		for(int yrow=0;yrow<runsize.height;yrow++)
		{
			for(int xcol=0;xcol<runsize.width;xcol++)
			{	
				//per-pixel operations start here
				int _yrow = yrow;
				int _xcol = xcol;
				if (useFastQuadMode) { _yrow = 2*yrow; _xcol = 2*xcol; }
				Mat FeatureTestMat;
				int sample_index = -1;
				float cellresponse = 0;
				Mat responseLabelMat;
				TSegment::SAMPLE_LABEL responseLabel;
				Vec4b yuva = YUVAArea.at<Vec4b>(_yrow,_xcol);
				Vec3b bgr;
				bgr[0] = yuva[0];bgr[1] = yuva[1];bgr[2] = yuva[2];
				//build features
				bool bSolvedbyLUT = true;
				BuildAndTestFeatures(false,_yrow,_xcol,bgr,GrayLBP,LbpChannel1,LbpChannel2,
									 FeatureTestMat,&sample_index,responseLabelMat,responseLabel,
									 &cellresponse,pColorLookupTable,bSolvedbyLUT);
				ResponseMask.at<float>(yrow,xcol) = cellresponse;
				if (useDiagMode)
				{
					Vec3f multiresponse;
					if (bSolvedbyLUT)
					{
						if (cellresponse == 1.) multiresponse = Vec3f(1.,0.,0.); //color predicted background as BLUE
						else if (cellresponse == 0.) multiresponse = Vec3f(0.,0.,0.); //color predicted foreground as BLACK
					}
					else multiresponse = Vec3f(0.,cellresponse,1.-cellresponse); //texture backgnd=GREEN; foregnd=RED
					MultiChannelMask.at<Vec3f>(yrow,xcol) = multiresponse;
				}
			}				
		} //end for
		if (useFastQuadMode) 
		{
			cv::resize(ResponseMask, ResponseMask, Size(), 2., 2., cv::INTER_LINEAR);
			medianBlur(ResponseMask,ResponseMask,3);
			ResponseMask = ResponseMask(Rect(0,0,YUVAArea.cols,YUVAArea.rows));
			if (useDiagMode)
			{
				cv::resize(MultiChannelMask, MultiChannelMask, Size(), 2., 2., cv::INTER_LINEAR);
				MultiChannelMask = MultiChannelMask(Rect(0,0,YUVAArea.cols,YUVAArea.rows));
			}
		}
		ResponseMask.convertTo(MaskOut, CV_8UC1, 255.);
		if (useDiagMode) MultiChannelMask.convertTo(MultiMaskOut, CV_8UC3, 255.);
	}
	catch (std::exception &e)
	{
		cout << "run classfr error" << endl;
	}
	cout << "run classfr done" << endl;
}

bool TSegment::IsClassifierValid()
{
	if ((cfr_type == TSegment::MLP_TYPE) && pMLP == nullptr ||
		(cfr_type == TSegment::SVM_TYPE) && pSVM == nullptr ||
		(cfr_type == TSegment::KNN_TYPE) && pKNN == nullptr ||
		pColorLookupTable == nullptr)
		return false;
	else return true;
}

