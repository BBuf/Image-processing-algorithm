#pragma once

#include <algorithm>
#include <cmath>
#include <queue>
#include <vector>
#include <opencv2/imgproc.hpp>

namespace canny_steps {

// Compare each pixel with the two neighbors along its quantized gradient.
// The asymmetric tie rule retains only one side of a two-pixel plateau.
inline cv::Mat1f suppress(const cv::Mat1f& dx, const cv::Mat1f& dy) {
    cv::Mat1f magnitude;
    cv::magnitude(dx, dy, magnitude);
    cv::Mat1f peaks(magnitude.size(), 0.0f);
    const float tan22 = std::sqrt(2.0f) - 1.0f;
    for (int y = 1; y + 1 < magnitude.rows; ++y) {
        for (int x = 1; x + 1 < magnitude.cols; ++x) {
            const float gx = dx(y, x), gy = dy(y, x);
            int row = 0, col = 1;
            if (std::abs(gx) <= tan22 * std::abs(gy)) {
                row = 1;
                col = 0;
            } else if (std::abs(gy) > tan22 * std::abs(gx)) {
                row = gx * gy > 0 ? 1 : -1;
            }
            const float value = magnitude(y, x);
            if (value > magnitude(y - row, x - col) &&
                value >= magnitude(y + row, x + col))
                peaks(y, x) = value;
        }
    }
    return peaks;
}

// Flood from every strong seed through eight-connected weak peaks.
inline cv::Mat1b link(const cv::Mat1f& peaks, float low, float high) {
    cv::Mat1b edges(peaks.size(), uchar(0));
    std::queue<cv::Point> pending;
    for (int y = 0; y < peaks.rows; ++y) {
        for (int x = 0; x < peaks.cols; ++x) {
            if (peaks(y, x) >= high) {
                edges(y, x) = 255;
                pending.emplace(x, y);
            }
        }
    }
    const cv::Rect bounds(0, 0, peaks.cols, peaks.rows);
    while (!pending.empty()) {
        const cv::Point seed = pending.front();
        pending.pop();
        for (int j = -1; j <= 1; ++j) {
            for (int i = -1; i <= 1; ++i) {
                const cv::Point p = seed + cv::Point(i, j);
                if (bounds.contains(p) && !edges(p) && peaks(p) >= low) {
                    edges(p) = 255;
                    pending.push(p);
                }
            }
        }
    }
    return edges;
}

inline cv::Mat1b detect(const cv::Mat1b& gray) {
    cv::Mat1b smooth;
    cv::GaussianBlur(gray, smooth, cv::Size(3, 3), 1.0, 1.0, cv::BORDER_REPLICATE);
    cv::Mat1f dx, dy;
    cv::Sobel(smooth, dx, CV_32F, 1, 0);
    cv::Sobel(smooth, dy, CV_32F, 0, 1);
    const cv::Mat1f peaks = suppress(dx, dy);
    std::vector<float> positive;
    for (float peak : peaks)
        if (peak > 0) positive.push_back(peak);
    if (positive.empty()) return cv::Mat1b(gray.size(), uchar(0));
    auto threshold = positive.begin() + (positive.size() - 1) * 4 / 5;
    std::nth_element(positive.begin(), threshold, positive.end());
    return link(peaks, *threshold * 0.5f, *threshold);
}

}  // namespace canny_steps
