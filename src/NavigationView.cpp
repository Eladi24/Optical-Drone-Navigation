#include "NavigationView.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>

namespace {
bool valid(const NavigationView::LatLng& p) { return p.first != 0.0 || p.second != 0.0; }

const cv::Scalar kTruth(255, 255, 255);     // white
const cv::Scalar kEstimate(255, 0, 255);    // magenta
const cv::Scalar kRawDot(230, 200, 60);     // muted cyan-blue
const cv::Scalar kCross(170, 170, 170);     // crosshair grey
const cv::Scalar kStart(203, 105, 255);     // pink
const cv::Scalar kGood(0, 200, 0), kMid(0, 165, 255), kBad(0, 0, 255);
const cv::Scalar kChrome(38, 38, 38);       // header + gaps

cv::Scalar errorColour(double m) { return m < 50.0 ? kGood : (m < 150.0 ? kMid : kBad); }
}  // namespace

NavigationView::NavigationView(const cv::Mat& map, Project to_map_px, const std::vector<LatLng>* full_gt_path,
                               double map_mpp, int panel_height, double margin_m)
    : to_px_(std::move(to_map_px)), mpp_(map_mpp)
{
    crop_ = cv::Rect(0, 0, map.cols, map.rows);
    if (full_gt_path) {
        int x0 = std::numeric_limits<int>::max(), y0 = x0, x1 = std::numeric_limits<int>::min(), y1 = x1, n = 0;
        for (const auto& g : *full_gt_path) {
            if (!valid(g)) continue;
            const cv::Point p = to_px_(g.first, g.second);
            x0 = std::min(x0, p.x); y0 = std::min(y0, p.y); x1 = std::max(x1, p.x); y1 = std::max(y1, p.y);
            ++n;
        }
        if (n >= 2) {
            const int m = mpp_ > 0.0 ? static_cast<int>(std::lround(margin_m / mpp_)) : 0;
            const cv::Rect box = cv::Rect(cv::Point(x0 - m, y0 - m), cv::Point(x1 + m + 1, y1 + m + 1)) &
                                 cv::Rect(0, 0, map.cols, map.rows);
            if (box.width > 1 && box.height > 1) {
                crop_ = box;
                has_gt_ = true;
            }
        }
    }
    cv::Mat grey, dim;
    cv::cvtColor(map(crop_), grey, cv::COLOR_BGR2GRAY);
    cv::cvtColor(grey, dim, cv::COLOR_GRAY2BGR);
    dim.convertTo(dim, -1, 0.55, 0.0);   // dimmed + greyscale so the coloured paths stand out
    scale_ = static_cast<double>(panel_height) / crop_.height;
    cv::resize(dim, base_, cv::Size(std::max(1, static_cast<int>(std::lround(crop_.width * scale_))), panel_height),
               0, 0, cv::INTER_AREA);
    layout_ = chooseLayout(panelCount(), base_.size());
    ui_ = std::max(1.0, (layout_.width * base_.cols + (layout_.width - 1) * kGap) / 1800.0);
}

cv::Size NavigationView::chooseLayout(int k, cv::Size panel)
{
    const std::vector<cv::Size> candidates = k == 3 ? std::vector<cv::Size>{{3, 1}, {2, 2}, {1, 3}}
                                                    : std::vector<cv::Size>{{1, 1}};
    cv::Size best = candidates.front();
    double best_scale = -1.0;
    for (const cv::Size& g : candidates) {   // in order of increasing rows: a tie keeps the flatter grid
        const double w = g.width * panel.width + (g.width - 1) * kGap;
        const double h = kLegend + g.height * (kTitle + panel.height) + (g.height - 1) * kGap;
        const double scale = std::min(kFitW / w, kFitH / h);
        if (scale > best_scale + 1e-9) { best_scale = scale; best = g; }
    }
    return best;
}

cv::Point NavigationView::panelOrigin(int i) const
{
    const int c = i % layout_.width, r = i / layout_.width;
    return {c * (base_.cols + kGap), legendHeight() + titleHeight() + r * (titleHeight() + base_.rows + kGap)};
}

bool NavigationView::edgePoint(cv::Point2d p, cv::Size panel, int inset, cv::Point2d& edge)
{
    if (p.x >= 0.0 && p.y >= 0.0 && p.x <= panel.width - 1.0 && p.y <= panel.height - 1.0) return false;
    const cv::Point2d c((panel.width - 1) / 2.0, (panel.height - 1) / 2.0);
    const double hx = std::max(0.0, c.x - inset), hy = std::max(0.0, c.y - inset);
    const cv::Point2d d = p - c;   // non-zero: p is outside, c inside
    double t = std::numeric_limits<double>::infinity();
    if (std::abs(d.x) > 1e-12) t = std::min(t, hx / std::abs(d.x));
    if (std::abs(d.y) > 1e-12) t = std::min(t, hy / std::abs(d.y));
    edge = c + d * t;
    return true;
}

cv::Point2d NavigationView::toPanel(double lat, double lng) const
{
    const cv::Point p = to_px_(lat, lng);
    return {(p.x - crop_.x) * scale_, (p.y - crop_.y) * scale_};
}

cv::Mat NavigationView::render(const std::vector<LatLng>& gt_drawn, const std::vector<LatLng>& raw,
                               const std::vector<LatLng>& filtered, const LatLng& start) const
{
    auto pt = [&](const LatLng& ll) {
        const cv::Point2d p = toPanel(ll.first, ll.second);
        return cv::Point(static_cast<int>(std::lround(p.x)), static_cast<int>(std::lround(p.y)));
    };
    auto drawPath = [&](cv::Mat& img, const std::vector<LatLng>& path, const cv::Scalar& c, int thick) {
        for (size_t i = 1; i < path.size(); ++i)
            if (valid(path[i - 1]) && valid(path[i])) cv::line(img, pt(path[i - 1]), pt(path[i]), c, thick, cv::LINE_AA);
    };
    auto lastValid = [](const std::vector<LatLng>& v) -> const LatLng* {
        for (auto it = v.rbegin(); it != v.rend(); ++it) if (valid(*it)) return &*it;
        return nullptr;
    };
    const LatLng* cur_gt  = lastValid(gt_drawn);
    const LatLng* cur_est = lastValid(filtered);
    const LatLng* cross   = cur_gt ? cur_gt : cur_est;

    auto decorate = [&](cv::Mat& img, bool show_truth_dot, bool show_est_dot) {
        if (cross) {
            const cv::Point c = pt(*cross);
            cv::line(img, {c.x, 0}, {c.x, img.rows - 1}, kCross, 1);
            cv::line(img, {0, c.y}, {img.cols - 1, c.y}, kCross, 1);
        }
        if (valid(start)) cv::circle(img, pt(start), 7, kStart, -1, cv::LINE_AA);
        if (show_truth_dot && cur_gt) {
            cv::circle(img, pt(*cur_gt), 7, kTruth, -1, cv::LINE_AA);
            cv::circle(img, pt(*cur_gt), 8, cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
        }
        if (show_est_dot && cur_est) {
            cv::circle(img, pt(*cur_est), 7, kEstimate, -1, cv::LINE_AA);
            cv::circle(img, pt(*cur_est), 8, cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
        }
    };

    // Off-panel markers (see edgePoint). Raw matches: a short tick on the border per match + a running count. Current
    // estimate: an arrow on the border pointing at it, labelled with its distance from the current truth (or start).
    const cv::Size psz = base_.size();
    const double u0 = ui_;
    auto label = [&](cv::Mat& img, const std::string& txt, cv::Point at, const cv::Scalar& col) {
        int base = 0;
        const double fs = 0.5 * u0;
        const int th = std::max(1, static_cast<int>(std::lround(u0)));
        const cv::Size ts = cv::getTextSize(txt, cv::FONT_HERSHEY_SIMPLEX, fs, th, &base);
        at.x = std::clamp(at.x, 4, std::max(4, img.cols - ts.width - 4));
        at.y = std::clamp(at.y, ts.height + 4, std::max(ts.height + 4, img.rows - base - 4));
        cv::rectangle(img, at + cv::Point(-3, base + 2), at + cv::Point(ts.width + 3, -ts.height - 3), kChrome, -1);
        cv::putText(img, txt, at, cv::FONT_HERSHEY_SIMPLEX, fs, col, th, cv::LINE_AA);
    };
    auto offPanelEstimate = [&](cv::Mat& img) {
        if (!cur_est) return;
        cv::Point2d e;
        const cv::Point2d p = toPanel(cur_est->first, cur_est->second);
        if (!edgePoint(p, psz, static_cast<int>(std::lround(14 * u0)), e)) return;
        cv::Point2d dir = p - e;
        dir *= 1.0 / std::max(1e-9, std::hypot(dir.x, dir.y));
        const double len = 26 * u0;
        const cv::Point tip(static_cast<int>(std::lround(e.x + dir.x * 10 * u0)),
                            static_cast<int>(std::lround(e.y + dir.y * 10 * u0)));
        const cv::Point tail(static_cast<int>(std::lround(tip.x - dir.x * len)),
                             static_cast<int>(std::lround(tip.y - dir.y * len)));
        cv::arrowedLine(img, tail, tip, cv::Scalar(0, 0, 0), std::max(3, static_cast<int>(std::lround(5 * u0))),
                        cv::LINE_AA, 0, 0.45);
        cv::arrowedLine(img, tail, tip, kEstimate, std::max(2, static_cast<int>(std::lround(3 * u0))), cv::LINE_AA, 0,
                        0.45);
        const LatLng* ref = cur_gt ? cur_gt : (valid(start) ? &start : nullptr);
        std::string txt = "estimate off-panel";
        if (ref) {
            const cv::Point2d r = toPanel(ref->first, ref->second);
            const double m = std::hypot(p.x - r.x, p.y - r.y) / scale_ * mpp_;
            char buf[64];
            std::snprintf(buf, sizeof(buf), m >= 1000.0 ? "estimate %.1f km off" : "estimate %.0f m off",
                          m >= 1000.0 ? m / 1000.0 : m);
            txt = buf;
        }
        label(img, txt, cv::Point(static_cast<int>(std::lround(tail.x - dir.x * 8 * u0 - (dir.x > 0 ? 140 * u0 : 0))),
                                  static_cast<int>(std::lround(tail.y - dir.y * 12 * u0))), kEstimate);
    };

    cv::Mat est = base_.clone();
    int raw_off = 0;
    const int tick_inset = static_cast<int>(std::lround(3 * u0));
    for (const auto& r : raw) {
        if (!valid(r)) continue;
        cv::Point2d e;
        const cv::Point2d p = toPanel(r.first, r.second);
        if (edgePoint(p, psz, tick_inset, e)) {
            ++raw_off;
            cv::Point2d dir = p - e;
            dir *= 1.0 / std::max(1e-9, std::hypot(dir.x, dir.y));
            const cv::Point a(static_cast<int>(std::lround(e.x)), static_cast<int>(std::lround(e.y)));
            const cv::Point b(static_cast<int>(std::lround(e.x - dir.x * 7 * u0)),
                              static_cast<int>(std::lround(e.y - dir.y * 7 * u0)));
            cv::line(est, a, b, kRawDot, std::max(1, static_cast<int>(std::lround(2 * u0))), cv::LINE_AA);
        } else {
            cv::circle(est, pt(r), 2, kRawDot, -1, cv::LINE_AA);
        }
    }
    drawPath(est, filtered, kEstimate, 2);
    decorate(est, false, true);
    if (raw_off > 0)
        label(est, std::to_string(raw_off) + " raw off-panel", cv::Point(static_cast<int>(10 * u0),
              static_cast<int>(est.rows - 12 * u0)), kRawDot);
    offPanelEstimate(est);

    std::vector<cv::Mat> panels;
    std::vector<std::string> titles;
    if (has_gt_) {
        cv::Mat truth = base_.clone();
        drawPath(truth, gt_drawn, kTruth, 3);
        decorate(truth, true, false);

        cv::Mat ov = base_.clone();
        const size_t n = std::min(gt_drawn.size(), filtered.size());
        for (size_t i = 0; i < n; ++i) {
            if (!valid(gt_drawn[i]) || !valid(filtered[i])) continue;
            const cv::Point a = pt(filtered[i]), b = pt(gt_drawn[i]);
            const double err_m = std::hypot(a.x - b.x, a.y - b.y) / scale_ * mpp_;
            cv::line(ov, a, b, errorColour(err_m), 1, cv::LINE_AA);
        }
        drawPath(ov, gt_drawn, kTruth, 2);
        drawPath(ov, filtered, kEstimate, 2);
        decorate(ov, true, true);
        offPanelEstimate(ov);

        panels = {truth, est, ov};
        titles = {"TRUTH", "ESTIMATE", "OVERLAY + ERROR"};
    } else {
        panels = {est};
        titles = {"ESTIMATE (no ground truth)"};
    }

    const int pw = base_.cols, ph = base_.rows, k = static_cast<int>(panels.size());
    const int gc = layout_.width, gr = layout_.height;
    const double u = ui_;
    cv::Mat out(legendHeight() + gr * (titleHeight() + ph) + (gr - 1) * kGap, gc * pw + (gc - 1) * kGap, base_.type(),
                kChrome);
    for (int i = 0; i < k; ++i) {
        const cv::Point o = panelOrigin(i);
        panels[i].copyTo(out(cv::Rect(o.x, o.y, pw, ph)));
        // Title in the band above the panel, shrunk to fit it (tall, narrow flights give narrow panels).
        double fs = 0.75 * u;
        const int th = std::max(2, static_cast<int>(std::lround(2 * u)));
        int base = 0;
        while (fs > 0.35 && cv::getTextSize(titles[i], cv::FONT_HERSHEY_SIMPLEX, fs, th, &base).width > pw - 16)
            fs -= 0.05;
        cv::putText(out, titles[i], {o.x + static_cast<int>(8 * u), o.y - static_cast<int>(10 * u)},
                    cv::FONT_HERSHEY_SIMPLEX, fs, cv::Scalar(235, 235, 235), th, cv::LINE_AA);
    }
    // Legend row, full width, once above the grid.
    auto U = [&](double v) { return static_cast<int>(std::lround(v * u)); };
    int x = U(10);
    const int y = U(24);
    const int lt = std::max(1, U(1));
    auto item = [&](const char* label, const cv::Scalar& col, bool dot) {
        if (dot) cv::circle(out, {x + U(10), y - U(5)}, U(4), col, -1, cv::LINE_AA);
        else     cv::line(out, {x, y - U(5)}, {x + U(22), y - U(5)}, col, U(3), cv::LINE_AA);
        cv::putText(out, label, {x + U(28), y}, cv::FONT_HERSHEY_SIMPLEX, 0.5 * u, cv::Scalar(215, 215, 215), lt,
                    cv::LINE_AA);
        int base = 0;
        x += U(40) + cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5 * u, lt, &base).width;
    };
    if (has_gt_) item("truth", kTruth, false);
    item("estimate", kEstimate, false);
    item("raw match", kRawDot, true);
    if (has_gt_) {
        item("error <50 m", kGood, false);
        item("<150 m", kMid, false);
        item(">150 m", kBad, false);
    }
    return out;
}
