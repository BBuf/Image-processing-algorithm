#include <iostream>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    const cv::Mat actual = cv::imread(argv[1], cv::IMREAD_UNCHANGED);
    const cv::Mat expected = cv::imread(argv[2], cv::IMREAD_UNCHANGED);
    if (actual.empty() || expected.empty() || actual.size() != expected.size()
        || actual.type() != expected.type()) return 1;
    const double error = cv::norm(actual, expected, cv::NORM_INF);
    std::cout << actual.cols << " x " << actual.rows << ", max channel difference " << error << '\n';
    return error == 0 ? 0 : 1;
}
