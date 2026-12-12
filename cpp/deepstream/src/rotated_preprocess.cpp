// Custom nvdspreprocess tensor preparation for the face landmarker.
//
// nvdspreprocess scales the axis-aligned bounding box of each detected face
// into a processing surface. This library samples the image region the
// reference landmarker sees (a rotated square of side max(ROI width, height))
// out of that surface and writes the landmarker input tensor directly:
//
//   RGBA processing surface -> rotated RGB crop -> NHWC float32 [1,256,256,3]
//
// The kernel is compiled at runtime with NVRTC because the DeepStream runtime
// image ships the CUDA libraries and headers but not nvcc. nvinfer consumes the
// tensor with input-tensor-from-meta=1, so its own preprocessing is skipped.

// The DeepStream runtime image ships a flattened CUDA header set without the
// crt/ subdirectory that cuda_runtime.h expects. This library only uses the
// CUDA driver API and NVRTC, so skip the runtime header before the
// DeepStream headers pull it in.
#include <cuda.h>
#define __CUDA_RUNTIME_H__ 1
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
// nvdsmeta.h (pulled in by the ROI header) refers to NvDsRoiMeta before the
// ROI header defines it; forward-declare it first.
struct NvDsRoiMeta;
#include <gstnvdsmeta.h>
#include <nvds_roi_meta.h>
#include <nvbufsurface.h>
#include <nvdspreprocess_interface.h>
#undef __CUDA_RUNTIME_H__

#include <nvrtc.h>

#include <glib.h>

constexpr float kPi = 3.14159265358979323846f;
constexpr int kDefaultLandmarkSize = 256;
constexpr float kDefaultRoiScale = 1.5f;

// CustomCtx is declared by nvdspreprocess_interface.h; the definition is
// shared by initLib, the tensor preparation hook and deInitLib.
struct CustomCtx {
  int gpu_id = 0;
  int landmark_size = kDefaultLandmarkSize;
  float roi_scale = kDefaultRoiScale;
  CUdevice device = 0;
  CUcontext context = nullptr;
  CUmodule module = nullptr;
  CUfunction kernel = nullptr;
  CUstream stream = nullptr;
};

namespace {

// Restores the thread's previous CUDA context, so initializing this library or
// running a kernel does not leak DeepStream's context into the caller.
struct ScopedContext {
  CUcontext previous = nullptr;
  ScopedContext() { cuCtxGetCurrent(&previous); }
  ~ScopedContext() { cuCtxSetCurrent(previous); }
  ScopedContext(const ScopedContext&) = delete;
  ScopedContext& operator=(const ScopedContext&) = delete;
};

// The processing surface is a stretched, axis-aligned crop of the bounding
// rectangle of the rotated square the reference landmarker sees. The generated
// config uses 512x512 before the 256x256 rotated output to keep the double
// resampling loss small; the kernel uses whatever dimensions nvdspreprocess
// provides.
const char* const kKernelSource = R"cuda(
extern "C" __global__ void face_rotated_roi(
    const unsigned char* __restrict__ src,
    int src_w, int src_h, int src_pitch,
    float* __restrict__ dst,
    int out_size,
    float cx, float cy, float rw, float rh, float ct, float st,
    float pad_l, float pad_t, float out_scale,
    float crop_left, float crop_top,
    float scale_x, float scale_y)
{
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= out_size || y >= out_size) return;

  const float u = ((float)x - pad_l) / out_scale - rw * 0.5f;
  const float v = ((float)y - pad_t) / out_scale - rh * 0.5f;
  const float sx = cx + ct * u - st * v;
  const float sy = cy + st * u + ct * v;

  // The processing surface already is the clipped object rectangle, so points
  // outside the frame also fall outside the surface and stay black.
  float r = 0.0f, g = 0.0f, b = 0.0f;
  const float px = (sx - crop_left) * scale_x;
  const float py = (sy - crop_top) * scale_y;
  if (px >= 0.0f && py >= 0.0f && px <= (float)(src_w - 1) &&
      py <= (float)(src_h - 1)) {
    const int x0 = (int)floorf(px);
    const int y0 = (int)floorf(py);
    const int x1 = min(x0 + 1, src_w - 1);
    const int y1 = min(y0 + 1, src_h - 1);
    const float fx = px - (float)x0;
    const float fy = py - (float)y0;
    const unsigned char* row0 = src + (unsigned long long)y0 * src_pitch;
    const unsigned char* row1 = src + (unsigned long long)y1 * src_pitch;
    const unsigned char* p00 = row0 + (unsigned long long)x0 * 4;
    const unsigned char* p10 = row0 + (unsigned long long)x1 * 4;
    const unsigned char* p01 = row1 + (unsigned long long)x0 * 4;
    const unsigned char* p11 = row1 + (unsigned long long)x1 * 4;
    const float w00 = (1.0f - fx) * (1.0f - fy);
    const float w10 = fx * (1.0f - fy);
    const float w01 = (1.0f - fx) * fy;
    const float w11 = fx * fy;
    r = (p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11) *
        (1.0f / 255.0f);
    g = (p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11) *
        (1.0f / 255.0f);
    b = (p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11) *
        (1.0f / 255.0f);
  }

  float* out = dst + ((unsigned long long)y * out_size + x) * 3;
  out[0] = r;
  out[1] = g;
  out[2] = b;
}
)cuda";

int read_gpu_id(const char* config_path) {
  if (!config_path || !*config_path) return 0;
  GKeyFile* key_file = g_key_file_new();
  int gpu_id = 0;
  GError* error = nullptr;
  if (g_key_file_load_from_file(key_file, config_path, G_KEY_FILE_NONE, &error)) {
    const int value = g_key_file_get_integer(key_file, "property", "gpu-id", &error);
    if (!error) gpu_id = value;
  }
  if (error) g_error_free(error);
  g_key_file_free(key_file);
  return gpu_id;
}

bool compile_kernel(CustomCtx* ctx, std::string* error) {
  CUresult cu = cuInit(0);
  if (cu != CUDA_SUCCESS) {
    const char* text = "unknown";
    cuGetErrorString(cu, &text);
    *error = std::string("cuInit: ") + text;
    return false;
  }
  cu = cuDeviceGet(&ctx->device, ctx->gpu_id);
  if (cu != CUDA_SUCCESS) {
    const char* text = "unknown";
    cuGetErrorString(cu, &text);
    *error = std::string("cuDeviceGet: ") + text;
    return false;
  }
  int major = 0;
  int minor = 0;
  cu = cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                            ctx->device);
  if (cu == CUDA_SUCCESS) {
    cu = cuDeviceGetAttribute(&minor,
                              CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                              ctx->device);
  }
  if (cu != CUDA_SUCCESS || major <= 0) {
    const char* text = "unknown";
    cuGetErrorString(cu, &text);
    *error = std::string("cuDeviceGetAttribute: ") + text;
    return false;
  }
  cu = cuDevicePrimaryCtxRetain(&ctx->context, ctx->device);
  if (cu != CUDA_SUCCESS) {
    const char* text = "unknown";
    cuGetErrorString(cu, &text);
    *error = std::string("cuDevicePrimaryCtxRetain: ") + text;
    return false;
  }
  ScopedContext context_guard;
  cu = cuCtxSetCurrent(ctx->context);
  if (cu != CUDA_SUCCESS) {
    const char* text = "unknown";
    cuGetErrorString(cu, &text);
    *error = std::string("cuCtxSetCurrent: ") + text;
    return false;
  }

  nvrtcProgram program = nullptr;
  nvrtcResult result = nvrtcCreateProgram(&program, kKernelSource,
                                          "face_rotated_roi.cu", 0, nullptr,
                                          nullptr);
  if (result != NVRTC_SUCCESS) {
    *error = std::string("nvrtcCreateProgram: ") + nvrtcGetErrorString(result);
    return false;
  }
  char architecture[64];
  std::snprintf(architecture, sizeof(architecture),
                "--gpu-architecture=compute_%d%d", major, minor);
  const char* options[] = {architecture, "--std=c++14"};
  result = nvrtcCompileProgram(program, 2, options);
  if (result != NVRTC_SUCCESS) {
    std::size_t log_size = 0;
    nvrtcGetProgramLogSize(program, &log_size);
    std::string log(log_size, '\0');
    if (log_size > 0) nvrtcGetProgramLog(program, log.data());
    *error = "nvrtcCompileProgram failed: " + log;
    nvrtcDestroyProgram(&program);
    return false;
  }
  std::size_t ptx_size = 0;
  result = nvrtcGetPTXSize(program, &ptx_size);
  if (result != NVRTC_SUCCESS || ptx_size == 0) {
    *error = std::string("nvrtcGetPTXSize: ") + nvrtcGetErrorString(result);
    nvrtcDestroyProgram(&program);
    return false;
  }
  std::string ptx(ptx_size, '\0');
  result = nvrtcGetPTX(program, ptx.data());
  nvrtcDestroyProgram(&program);
  if (result != NVRTC_SUCCESS) {
    *error = std::string("nvrtcGetPTX: ") + nvrtcGetErrorString(result);
    return false;
  }

  cu = cuModuleLoadDataEx(&ctx->module, ptx.c_str(), 0, nullptr, nullptr);
  if (cu != CUDA_SUCCESS) {
    const char* text = "unknown";
    cuGetErrorString(cu, &text);
    *error = std::string("cuModuleLoadDataEx: ") + text;
    return false;
  }
  cu = cuModuleGetFunction(&ctx->kernel, ctx->module, "face_rotated_roi");
  if (cu != CUDA_SUCCESS) {
    const char* text = "unknown";
    cuGetErrorString(cu, &text);
    *error = std::string("cuModuleGetFunction: ") + text;
    return false;
  }
  cu = cuStreamCreate(&ctx->stream, CU_STREAM_NON_BLOCKING);
  if (cu != CUDA_SUCCESS) {
    const char* text = "unknown";
    cuGetErrorString(cu, &text);
    *error = std::string("cuStreamCreate: ") + text;
    return false;
  }
  return true;
}

bool parse_landmark_size(const CustomInitParams& initparams, int* value) {
  const auto it = initparams.user_configs.find("landmark-size");
  if (it == initparams.user_configs.end() || it->second.empty()) return true;
  try {
    *value = std::stoi(it->second);
  } catch (const std::exception&) {
    return false;
  }
  return *value > 0;
}

bool parse_roi_scale(const CustomInitParams& initparams, float* value) {
  const auto it = initparams.user_configs.find("roi-scale");
  if (it == initparams.user_configs.end() || it->second.empty()) return true;
  try {
    *value = std::stof(it->second);
  } catch (const std::exception&) {
    return false;
  }
  return *value > 0.0f;
}

bool launch(CustomCtx* ctx,
            const NvDsPreProcessUnit& unit,
            const NvBufSurfaceParams& surface,
            float* dst,
            std::string* error) {
  const NvDsObjectMeta* object = unit.roi_meta.object_meta;
  if (!object) {
    *error = "preprocess unit has no object metadata";
    return false;
  }
  const NvBbox_Coords& box = object->detector_bbox_info.org_bbox_coords;
  float box_w = box.width;
  float box_h = box.height;
  if (box_w <= 0.0f || box_h <= 0.0f) {
    box_w = object->rect_params.width;
    box_h = object->rect_params.height;
  }
  if (box_w <= 0.0f || box_h <= 0.0f) {
    *error = "face object has an empty detector box";
    return false;
  }
  float cx = object->detector_bbox_info.org_bbox_coords.left + box_w * 0.5f;
  float cy = object->detector_bbox_info.org_bbox_coords.top + box_h * 0.5f;
  float rw = ctx->roi_scale * box_w;
  float rh = ctx->roi_scale * box_h;
  float theta = object->rect_params.rotation_angle * (kPi / 180.0f);
  if (!std::isfinite(theta)) theta = 0.0f;
  float ct = std::cos(theta);
  float st = std::sin(theta);

  const unsigned char* src =
      static_cast<const unsigned char*>(unit.converted_frame_ptr);
  if (!src) {
    *error = "preprocess unit has no converted frame";
    return false;
  }
  float crop_left = static_cast<float>(unit.roi_meta.roi.left);
  float crop_top = static_cast<float>(unit.roi_meta.roi.top);
  float scale_x = static_cast<float>(unit.roi_meta.scale_ratio_x);
  float scale_y = static_cast<float>(unit.roi_meta.scale_ratio_y);
  if (!(scale_x > 0.0f) || !(scale_y > 0.0f)) {
    *error = "preprocess unit has invalid scale ratios";
    return false;
  }

  int src_w = static_cast<int>(surface.width);
  int src_h = static_cast<int>(surface.height);
  int src_pitch = static_cast<int>(surface.pitch);
  int out_size = ctx->landmark_size;
  float out_scale = std::min(static_cast<float>(out_size) / rw,
                             static_cast<float>(out_size) / rh);
  float pad_l = (static_cast<float>(out_size) - rw * out_scale) * 0.5f;
  float pad_t = (static_cast<float>(out_size) - rh * out_scale) * 0.5f;

  void* args[] = {&src,      &src_w,     &src_h,     &src_pitch, &dst,
                  &out_size, &cx,        &cy,        &rw,        &rh,
                  &ct,       &st,        &pad_l,     &pad_t,     &out_scale,
                  &crop_left, &crop_top, &scale_x,   &scale_y};
  const unsigned int block = 16;
  const unsigned int grid =
      (static_cast<unsigned int>(out_size) + block - 1) / block;
  ScopedContext context_guard;
  CUresult cu = cuCtxSetCurrent(ctx->context);
  if (cu != CUDA_SUCCESS) {
    const char* text = "unknown";
    cuGetErrorString(cu, &text);
    *error = std::string("cuCtxSetCurrent: ") + text;
    return false;
  }
  cu = cuLaunchKernel(ctx->kernel, grid, grid, 1, block, block, 1, 0,
                      ctx->stream, args, nullptr);
  if (cu != CUDA_SUCCESS) {
    const char* text = "unknown";
    cuGetErrorString(cu, &text);
    *error = std::string("cuLaunchKernel: ") + text;
    return false;
  }
  cu = cuStreamSynchronize(ctx->stream);
  if (cu != CUDA_SUCCESS) {
    const char* text = "unknown";
    cuGetErrorString(cu, &text);
    *error = std::string("cuStreamSynchronize: ") + text;
    return false;
  }
  return true;
}

void release_resources(CustomCtx* ctx) {
  if (!ctx || !ctx->context) return;
  {
    ScopedContext guard;
    cuCtxSetCurrent(ctx->context);
    if (ctx->stream) cuStreamDestroy(ctx->stream);
    if (ctx->module) cuModuleUnload(ctx->module);
    ctx->stream = nullptr;
    ctx->module = nullptr;
  }
  cuDevicePrimaryCtxRelease(ctx->device);
  ctx->context = nullptr;
}

}  // namespace

extern "C" CustomCtx* initLib(CustomInitParams initparams) {
  auto ctx = std::make_unique<CustomCtx>();
  ctx->gpu_id = read_gpu_id(initparams.config_file_path);
  if (!parse_landmark_size(initparams, &ctx->landmark_size) ||
      !parse_roi_scale(initparams, &ctx->roi_scale)) {
    std::fprintf(stderr,
                 "face_ds_preprocess: invalid landmark-size/roi-scale\n");
    return nullptr;
  }
  std::string error;
  if (!compile_kernel(ctx.get(), &error)) {
    std::fprintf(stderr, "face_ds_preprocess: %s\n", error.c_str());
    release_resources(ctx.get());
    return nullptr;
  }
  return ctx.release();
}

extern "C" void deInitLib(CustomCtx* ctx) {
  if (!ctx) return;
  release_resources(ctx);
  delete ctx;
}

extern "C" NvDsPreProcessStatus CustomTensorPreparation(
    CustomCtx* ctx, NvDsPreProcessBatch* batch, NvDsPreProcessCustomBuf*& buf,
    CustomTensorParams& tensorParam, NvDsPreProcessAcquirer* acquirer) {
  if (!ctx || !batch || !acquirer) return NVDSPREPROCESS_CUSTOM_TENSOR_FAILED;
  if (batch->units.empty()) return NVDSPREPROCESS_INVALID_PARAMS;
  if (batch->units.size() != 1) {
    std::fprintf(stderr,
                 "face_ds_preprocess: expected one unit per batch, got %zu\n",
                 batch->units.size());
    return NVDSPREPROCESS_CUSTOM_TENSOR_FAILED;
  }

  if (tensorParam.params.network_input_shape.empty()) {
    return NVDSPREPROCESS_CUSTOM_TENSOR_FAILED;
  }
  const NvDsPreProcessUnit& unit = batch->units.front();
  const NvBufSurfaceParams* surface = unit.roi_meta.converted_buffer;
  if (!surface) return NVDSPREPROCESS_CUSTOM_TENSOR_FAILED;
  if (surface->colorFormat != NVBUF_COLOR_FORMAT_RGBA) {
    std::fprintf(stderr, "face_ds_preprocess: expected RGBA, got format %d\n",
                 static_cast<int>(surface->colorFormat));
    return NVDSPREPROCESS_CUSTOM_TENSOR_FAILED;
  }
  if (surface->width < 2 || surface->height < 2 ||
      surface->pitch < static_cast<std::uint64_t>(surface->width) * 4) {
    std::fprintf(stderr,
                 "face_ds_preprocess: invalid processing surface %ux%u pitch %u\n",
                 surface->width, surface->height, surface->pitch);
    return NVDSPREPROCESS_CUSTOM_TENSOR_FAILED;
  }
  const std::size_t elements =
      static_cast<std::size_t>(ctx->landmark_size) * ctx->landmark_size * 3;
  if (tensorParam.params.buffer_size < elements * sizeof(float)) {
    std::fprintf(stderr,
                 "face_ds_preprocess: tensor buffer too small (%llu < %zu)\n",
                 static_cast<unsigned long long>(tensorParam.params.buffer_size),
                 elements * sizeof(float));
    return NVDSPREPROCESS_CUSTOM_TENSOR_FAILED;
  }

  buf = acquirer->acquire();
  if (!buf || !buf->memory_ptr) return NVDSPREPROCESS_CUSTOM_TENSOR_FAILED;

  std::string error;
  if (!launch(ctx, unit, *surface, static_cast<float*>(buf->memory_ptr),
              &error)) {
    std::fprintf(stderr, "face_ds_preprocess: %s\n", error.c_str());
    acquirer->release(buf);
    return NVDSPREPROCESS_CUSTOM_TENSOR_FAILED;
  }

  tensorParam.params.network_input_shape[0] =
      static_cast<int>(batch->units.size());
  return NVDSPREPROCESS_SUCCESS;
}
