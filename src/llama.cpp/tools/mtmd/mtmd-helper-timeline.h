// Timestamp-preserving RGB input for models that select frames in source time.
#pragma once
#include "mtmd.h"
#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <vector>

namespace mtmd_helper {
struct video_timeline {
    std::vector<double> timestamps;
    double duration = 0;
    int width = 0;
    int height = 0;
};

inline std::vector<size_t> sample_timestamps(const std::vector<double> & ts, double duration, size_t limit) {
    if (ts.empty() || !limit || !std::isfinite(duration) || duration <= 0) {
        throw std::invalid_argument("invalid full video duration or empty timeline");
    }
    for (size_t i = 0; i < ts.size(); ++i) {
        if (!std::isfinite(ts[i]) || ts[i] < 0 || ts[i] > duration || (i && ts[i] <= ts[i-1])) {
            throw std::invalid_argument("video timestamps must increase within the full duration");
        }
    }
    std::vector<size_t> selected;
    const size_t count = std::min(ts.size(), limit);
    for (size_t i = 0; i < count; ++i) {
        size_t idx = i;
        if (ts.size() > limit && count > 1) {
            const double step = (ts.back() - ts.front()) / (count - 1);
            const double t = i + 1 == count ? ts.back() : ts.front() + step * i;
            auto it = std::lower_bound(ts.begin(), ts.end(), t);
            idx = std::min<size_t>(it - ts.begin(), ts.size() - 1);
            if (idx && t - ts[idx-1] <= ts[idx] - t) { --idx; }
        }
        if (selected.empty() || selected.back() != idx) { selected.push_back(idx); }
    }
    return selected;
}

inline std::pair<int, int> frame_dimensions(int w, int h, int max_pixels, int stride) {
    if (w <= 0 || h <= 0 || std::max(w, h) > 200LL * std::min(w, h) || stride <= 0 || max_pixels < stride * stride) {
        throw std::invalid_argument("invalid video dimensions or pixel budget");
    }
    const double ratio = std::min(1., std::sqrt(max_pixels / (double(w) * h)));
    int x = std::max(stride, int(w * ratio) / stride * stride);
    int y = std::max(stride, int(h * ratio) / stride * stride);
    while (int64_t(x) * y > max_pixels) { (x >= y ? x : y) -= stride; }
    return {x, y};
}

MTMD_API video_timeline probe_timeline(const std::vector<uint8_t> & data, int timeout_seconds);
using frame_consumer = std::function<void(mtmd::bitmap)>;
MTMD_API void decode_timeline_frames(const std::vector<uint8_t> & data, const std::vector<size_t> & indices,
                                     int width, int height, int timeout_seconds, const frame_consumer & consume);
}
