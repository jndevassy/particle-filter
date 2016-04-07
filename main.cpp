#include <iostream>

#include "imgprocess.h"

using namespace std;

int main()
{
    cout << "starting application..." << endl;
    PFilter* pi = new PFilter();
    pi->Run();
    cout << "done..." << endl;
    return 0;
}

