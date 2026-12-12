#include "../../Feature Extraction/canny_steps.hpp"
#include <iostream>

int main() {
    for (int size : {1, 2, 15}) {
        const cv::Mat1b flat(size, size, uchar(127));
        if (cv::countNonZero(canny_steps::detect(flat)) != 0) return 1;
    }

    cv::Mat1b step(13, 17, uchar(0));
    step.colRange(8, 17).setTo(255);
    const cv::Mat1b vertical = canny_steps::detect(step);
    const cv::Mat1b horizontal = canny_steps::detect(step.t());
    if (cv::countNonZero(vertical) != 11 ||
        cv::countNonZero(vertical != horizontal.t()) != 0) return 1;

    // The stronger diagonal neighbor must suppress the center only when
    // that diagonal agrees with the local gradient.
    cv::Mat1f dx(5, 5, 0.0f), dy(5, 5, 0.0f);
    dx(2, 2) = dy(2, 2) = 1.0f;
    dx(1, 1) = 3.0f;
    if (canny_steps::suppress(dx, dy)(2, 2) != 0) return 1;
    dy(2, 2) = -1.0f;
    if (canny_steps::suppress(dx, dy)(2, 2) == 0) return 1;

    cv::Mat1f peaks(7, 9, 0.0f);
    peaks(1, 1) = 10.0f;
    for (int k = 2; k <= 5; ++k) peaks(k, k) = 5.0f;
    peaks(1, 7) = 5.0f;
    const auto edges = canny_steps::link(peaks, 5.0f, 10.0f);
    if (cv::countNonZero(edges) != 5 || !edges(5, 5) || edges(1, 7)) return 1;
    std::cout << "Flat, axis-aligned, diagonal and connected-edge checks passed.\n";
}
