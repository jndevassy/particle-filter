#include <iostream>

#include "imgprocess.h"

using namespace std;

int main()
{
    cout << "starting application..." << endl;
    ImgProcess* pi = new ImgProcess();
    pi->Initialize();
    cout << "done..." << endl;
    return 0;
}

