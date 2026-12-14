#pragma once

#include <face/face.hpp>

#include <opencv2/core.hpp>

#include <string>
#include <vector>

// Shared annotation rendering (port of cpp/src/draw.{h,cpp} and
// faceframework/annotate.py). Takes the shared face::Face so both backends
// and the GTK example render identically.

// Detection box + score + the 14 overlay points (eye boundaries, iris
// centers, mouth corners).
void draw_face(cv::Mat& bgr, const face::Face& face);

// Multi-line HUD, black outline + green text (app.py _draw_hud).
void draw_hud(cv::Mat& bgr, const std::vector<std::string>& lines);
