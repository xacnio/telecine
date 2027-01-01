/* NVDEC behind NVIDIA's bitstream parser: Annex B H.264 and HEVC or AV1 OBUs
   go in, NV12 frames come out in system memory, in display order. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>
#include "dynlink_cuda.h"
#include "dynlink_nvcuvid.h"

enum { TC_H264, TC_HEVC, TC_AV1 };

/* Frames shown by one parse call wait here; a flush shows at most a DPB's worth. */
#define QUEUE 32

typedef CUresult CUDAAPI tcuMemAllocHost_v2(void **pp, size_t bytesize);
typedef CUresult CUDAAPI tcuMemFreeHost(void *p);

static struct {
    tcuInit *init;
    tcuDeviceGet *device_get;
    tcuD3D11GetDevices *d3d11_devices;
    tcuCtxCreate_v2 *ctx_create;
    tcuCtxDestroy_v2 *ctx_destroy;
    tcuCtxPushCurrent_v2 *push;
    tcuCtxPopCurrent_v2 *pop;
    tcuMemcpy2D_v2 *copy;
    tcuMemAllocHost_v2 *alloc_host;
    tcuMemFreeHost *free_host;
    tcuvidGetDecoderCaps *caps;
    tcuvidCreateDecoder *create_decoder;
    tcuvidDestroyDecoder *destroy_decoder;
    tcuvidDecodePicture *decode;
    tcuvidMapVideoFrame64 *map;
    tcuvidUnmapVideoFrame64 *unmap;
    tcuvidCreateVideoParser *create_parser;
    tcuvidParseVideoData *parse;
    tcuvidDestroyVideoParser *destroy_parser;
    tcuvidCtxLockCreate *lock_create;
    tcuvidCtxLockDestroy *lock_destroy;
    int loaded;
} api;

typedef struct {
    CUcontext ctx;
    CUvideoctxlock lock;
    CUvideoparser parser;
    CUvideodecoder decoder;
    cudaVideoCodec codec;
    /* Wanted output size, 0 for the picture's own. */
    uint32_t want_width, want_height;
    /* The decoder's coded and output sizes, and the size shown: the output
       size before it is made even. */
    uint32_t coded_width, coded_height, width, height, shown_width, shown_height;
    /* The colour matrix and range the stream gives. */
    int matrix, full_range;
    uint8_t *frames[QUEUE];
    size_t frame_bytes;
    int64_t times[QUEUE];
    int head, count;
    char err[256];
} tc_nvdec;

#define LOAD(lib, field, name) \
    if (!(api.field = (void *)GetProcAddress(lib, name))) return 0;

static int load(void) {
    static int tried;
    if (tried) return api.loaded;
    tried = 1;
    HMODULE cuda = LoadLibraryA("nvcuda.dll");
    HMODULE cuvid = LoadLibraryA("nvcuvid.dll");
    if (!cuda || !cuvid) return 0;
    LOAD(cuda, init, "cuInit");
    LOAD(cuda, device_get, "cuDeviceGet");
    LOAD(cuda, d3d11_devices, "cuD3D11GetDevices");
    LOAD(cuda, ctx_create, "cuCtxCreate_v2");
    LOAD(cuda, ctx_destroy, "cuCtxDestroy_v2");
    LOAD(cuda, push, "cuCtxPushCurrent_v2");
    LOAD(cuda, pop, "cuCtxPopCurrent_v2");
    LOAD(cuda, copy, "cuMemcpy2D_v2");
    LOAD(cuda, alloc_host, "cuMemAllocHost_v2");
    LOAD(cuda, free_host, "cuMemFreeHost");
    LOAD(cuvid, caps, "cuvidGetDecoderCaps");
    LOAD(cuvid, create_decoder, "cuvidCreateDecoder");
    LOAD(cuvid, destroy_decoder, "cuvidDestroyDecoder");
    LOAD(cuvid, decode, "cuvidDecodePicture");
    LOAD(cuvid, map, "cuvidMapVideoFrame64");
    LOAD(cuvid, unmap, "cuvidUnmapVideoFrame64");
    LOAD(cuvid, create_parser, "cuvidCreateVideoParser");
    LOAD(cuvid, parse, "cuvidParseVideoData");
    LOAD(cuvid, destroy_parser, "cuvidDestroyVideoParser");
    LOAD(cuvid, lock_create, "cuvidCtxLockCreate");
    LOAD(cuvid, lock_destroy, "cuvidCtxLockDestroy");
    api.loaded = api.init(0) == CUDA_SUCCESS;
    return api.loaded;
}

static int fail(tc_nvdec *d, const char *what, CUresult status) {
    if (!d->err[0]) snprintf(d->err, sizeof d->err, "%s failed (%d)", what, (int)status);
    return 0;
}

static void free_frames(tc_nvdec *d) {
    for (int i = 0; i < QUEUE; i++) {
        if (d->frames[i]) api.free_host(d->frames[i]);
        d->frames[i] = NULL;
    }
    d->head = d->count = 0;
}

static uint32_t even(uint32_t n) { return (n + 1) & ~1u; }

static int CUDAAPI on_sequence(void *user, CUVIDEOFORMAT *f) {
    tc_nvdec *d = user;
    int surfaces = f->min_num_decode_surfaces;
    if (f->bit_depth_luma_minus8 || f->chroma_format != cudaVideoChromaFormat_420) {
        snprintf(d->err, sizeof d->err, "only 8-bit 4:2:0 video decodes on NVDEC");
        return 0;
    }
    uint32_t shown_w = f->display_area.right - f->display_area.left;
    uint32_t shown_h = f->display_area.bottom - f->display_area.top;
    uint32_t width = even(d->want_width ? d->want_width : shown_w);
    uint32_t height = even(d->want_height ? d->want_height : shown_h);
    d->shown_width = d->want_width ? d->want_width : shown_w;
    d->shown_height = d->want_height ? d->want_height : shown_h;
    d->matrix = f->video_signal_description.matrix_coefficients;
    d->full_range = f->video_signal_description.video_full_range_flag;
    if (d->decoder && d->coded_width == f->coded_width && d->coded_height == f->coded_height
        && d->width == width && d->height == height)
        return surfaces;

    CUVIDDECODECAPS caps = {0};
    caps.eCodecType = f->codec;
    caps.eChromaFormat = f->chroma_format;
    CUresult status = api.caps(&caps);
    if (status != CUDA_SUCCESS) return fail(d, "Reading the NVDEC limits", status);
    if (!caps.bIsSupported) {
        snprintf(d->err, sizeof d->err, "this GPU can't decode the video's codec");
        return 0;
    }
    if (f->coded_width > caps.nMaxWidth || f->coded_height > caps.nMaxHeight) {
        snprintf(d->err, sizeof d->err, "the video is larger than NVDEC decodes (%ux%u)", caps.nMaxWidth, caps.nMaxHeight);
        return 0;
    }
    if (d->decoder) {
        api.destroy_decoder(d->decoder);
        d->decoder = NULL;
    }
    CUVIDDECODECREATEINFO ci = {0};
    ci.CodecType = f->codec;
    ci.ChromaFormat = f->chroma_format;
    ci.OutputFormat = cudaVideoSurfaceFormat_NV12;
    ci.DeinterlaceMode = f->progressive_sequence ? cudaVideoDeinterlaceMode_Weave : cudaVideoDeinterlaceMode_Adaptive;
    ci.ulCreationFlags = cudaVideoCreate_PreferCUVID;
    ci.ulNumDecodeSurfaces = surfaces;
    ci.ulNumOutputSurfaces = 2;
    ci.vidLock = d->lock;
    ci.ulWidth = ci.ulMaxWidth = f->coded_width;
    ci.ulHeight = ci.ulMaxHeight = f->coded_height;
    /* An odd shown size takes one more coded column or row instead of
       being scaled to an even one; the caller cuts it off. */
    int right = f->display_area.right, bottom = f->display_area.bottom;
    if (!d->want_width && (shown_w & 1) && (uint32_t)right < even(f->coded_width)) right++;
    if (!d->want_height && (shown_h & 1) && (uint32_t)bottom < even(f->coded_height)) bottom++;
    ci.display_area.left = (short)f->display_area.left;
    ci.display_area.top = (short)f->display_area.top;
    ci.display_area.right = (short)right;
    ci.display_area.bottom = (short)bottom;
    ci.ulTargetWidth = width;
    ci.ulTargetHeight = height;
    status = api.create_decoder(&d->decoder, &ci);
    if (status != CUDA_SUCCESS) return fail(d, "Creating the NVDEC decoder", status);
    if (d->width != width || d->height != height) free_frames(d);
    d->coded_width = f->coded_width;
    d->coded_height = f->coded_height;
    d->width = width;
    d->height = height;
    d->frame_bytes = (size_t)width * height * 3 / 2;
    return surfaces;
}

static int CUDAAPI on_decode(void *user, CUVIDPICPARAMS *pic) {
    tc_nvdec *d = user;
    if (!d->decoder) {
        snprintf(d->err, sizeof d->err, "a picture came before its sequence header");
        return 0;
    }
    CUresult status = api.decode(d->decoder, pic);
    return status == CUDA_SUCCESS ? 1 : fail(d, "Decoding a picture", status);
}

static int CUDAAPI on_display(void *user, CUVIDPARSERDISPINFO *info) {
    tc_nvdec *d = user;
    if (!info) return 1;
    if (d->count == QUEUE) {
        snprintf(d->err, sizeof d->err, "NVDEC showed more frames than it can hold");
        return 0;
    }
    int slot = (d->head + d->count) % QUEUE;
    CUresult status;
    if (!d->frames[slot]) {
        status = api.alloc_host((void **)&d->frames[slot], d->frame_bytes);
        if (status != CUDA_SUCCESS) return fail(d, "Allocating a frame", status);
    }
    CUVIDPROCPARAMS params = {0};
    params.progressive_frame = info->progressive_frame;
    params.top_field_first = info->top_field_first;
    params.unpaired_field = info->repeat_first_field < 0;
    unsigned long long frame = 0;
    unsigned int pitch = 0;
    status = api.map(d->decoder, info->picture_index, &frame, &pitch, &params);
    if (status != CUDA_SUCCESS) return fail(d, "Mapping a decoded frame", status);
    CUDA_MEMCPY2D copy = {0};
    copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
    copy.srcDevice = frame;
    copy.srcPitch = pitch;
    copy.dstMemoryType = CU_MEMORYTYPE_HOST;
    copy.dstHost = d->frames[slot];
    copy.dstPitch = d->width;
    copy.WidthInBytes = d->width;
    copy.Height = d->height;
    status = api.copy(&copy);
    if (status == CUDA_SUCCESS) {
        /* Chroma follows the luma rows of the output surface. */
        copy.srcDevice = frame + (unsigned long long)pitch * d->height;
        copy.dstHost = d->frames[slot] + (size_t)d->width * d->height;
        copy.Height = d->height / 2;
        status = api.copy(&copy);
    }
    api.unmap(d->decoder, frame);
    if (status != CUDA_SUCCESS) return fail(d, "Copying a decoded frame", status);
    d->times[slot] = info->timestamp;
    d->count++;
    return 1;
}

void tc_nvdec_close(tc_nvdec *d) {
    if (!d) return;
    if (d->ctx) {
        api.push(d->ctx);
        if (d->parser) api.destroy_parser(d->parser);
        if (d->decoder) api.destroy_decoder(d->decoder);
        free_frames(d);
        if (d->lock) api.lock_destroy(d->lock);
        CUcontext popped;
        api.pop(&popped);
        api.ctx_destroy(d->ctx);
    }
    free(d);
}

/* A decoder for `codec` on the GPU behind `device` (a D3D11 device, or NULL
   for the first one). Frames come out `width` x `height`, or at their own
   size where 0. */
int tc_nvdec_open(void *device, int codec, uint32_t width, uint32_t height, tc_nvdec **out, char *err) {
    *out = NULL;
    if (!load()) {
        snprintf(err, 256, "no NVIDIA decoder driver");
        return -1;
    }
    tc_nvdec *d = calloc(1, sizeof *d);
    if (!d) return -1;
    d->codec = codec == TC_HEVC ? cudaVideoCodec_HEVC : codec == TC_AV1 ? cudaVideoCodec_AV1 : cudaVideoCodec_H264;
    d->want_width = width;
    d->want_height = height;
    CUdevice dev = 0;
    unsigned int found = 0;
    CUresult status = CUDA_SUCCESS;
    if (!device || api.d3d11_devices(&found, &dev, 1, device, CU_D3D11_DEVICE_LIST_ALL) != CUDA_SUCCESS || !found)
        status = api.device_get(&dev, 0);
    if (status == CUDA_SUCCESS) status = api.ctx_create(&d->ctx, 0, dev);
    if (status != CUDA_SUCCESS) {
        snprintf(err, 256, "Starting CUDA failed (%d)", (int)status);
        tc_nvdec_close(d);
        return -1;
    }
    status = api.lock_create(&d->lock, d->ctx);
    CUVIDPARSERPARAMS p = {0};
    p.CodecType = d->codec;
    p.ulMaxNumDecodeSurfaces = 1;
    p.ulClockRate = 10000000;
    p.ulMaxDisplayDelay = 1;
    p.pUserData = d;
    p.pfnSequenceCallback = on_sequence;
    p.pfnDecodePicture = on_decode;
    p.pfnDisplayPicture = on_display;
    if (status == CUDA_SUCCESS) status = api.create_parser(&d->parser, &p);
    CUcontext popped;
    api.pop(&popped);
    if (status != CUDA_SUCCESS) {
        snprintf(err, 256, "Creating the NVDEC parser failed (%d)", (int)status);
        tc_nvdec_close(d);
        return -1;
    }
    *out = d;
    return 0;
}

/* Parses one sample at `time` (100 ns), or flushes with `end`. Shown frames
   queue up for `tc_nvdec_receive`. */
int tc_nvdec_send(tc_nvdec *d, const uint8_t *data, uint32_t size, int64_t time, int end, char *err) {
    CUVIDSOURCEDATAPACKET packet = {0};
    packet.payload = data;
    packet.payload_size = size;
    packet.timestamp = time;
    packet.flags = end ? CUVID_PKT_ENDOFSTREAM : CUVID_PKT_TIMESTAMP | CUVID_PKT_ENDOFPICTURE;
    api.push(d->ctx);
    CUresult status = api.parse(d->parser, &packet);
    CUcontext popped;
    api.pop(&popped);
    if (d->err[0]) {
        snprintf(err, 256, "%s", d->err);
        return -1;
    }
    if (status != CUDA_SUCCESS) {
        snprintf(err, 256, "Parsing the video failed (%d)", (int)status);
        return -1;
    }
    return 0;
}

/* How many shown frames wait. */
int tc_nvdec_ready(tc_nvdec *d) { return d->count; }

/* The next shown frame, 0 if none: `width` x `height` NV12, of which the
   top-left `shown` is the picture, and its colour matrix and range. Its
   bytes stay valid until the next send. */
int tc_nvdec_receive(tc_nvdec *d, const uint8_t **data, uint32_t *width, uint32_t *height, uint32_t *shown, int *colour,
                     int64_t *time) {
    if (!d->count) return 0;
    *data = d->frames[d->head];
    *width = d->width;
    *height = d->height;
    shown[0] = d->shown_width;
    shown[1] = d->shown_height;
    colour[0] = d->matrix;
    colour[1] = d->full_range;
    *time = d->times[d->head];
    d->head = (d->head + 1) % QUEUE;
    d->count--;
    return 1;
}
