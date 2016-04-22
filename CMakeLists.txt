cmake_minimum_required(VERSION 2.8)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++11")
project(pltrk)

find_package(OpenCV REQUIRED)

add_executable(pltrk main.cpp imgprocess.h imgprocess.cpp TSegment.h TSegment.cpp)
target_link_libraries(pltrk ${OpenCV_LIBS})
