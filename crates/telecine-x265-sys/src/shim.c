// A small C surface over x265, so Rust never mirrors x265_param's layout.

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "x265.h"

typedef struct {
    int width, height, fps;
    int keyint;
    const char *preset;
    const char *tune;
    // 0 CBR, 1 VBR, 2 CRF, 3 constant QP.
    int rc;
    int kbps, max_kbps;
    float crf;
    int qp;
    // Buffer of a constant bitrate in milliseconds, 0 for one second.
    int buffer_ms;
} tc_x265_config;

typedef struct {
    const uint8_t *data;
    int size;
    int64_t pts, dts;
    int key;
} tc_x265_packet;

typedef struct {
    x265_encoder *encoder;
    x265_picture *in, *out;
    int width, height;
    // x265 takes planar 4:2:0, so NV12 chroma is split into these.
    uint8_t *u, *v;
} tc_x265;

void tc_x265_close(tc_x265 *h);

tc_x265 *tc_x265_open(const tc_x265_config *c) {
    x265_param *p = x265_param_alloc();
    if (!p)
        return NULL;
    if (x265_param_default_preset(p, c->preset, c->tune) < 0) {
        x265_param_free(p);
        return NULL;
    }
    p->logLevel = X265_LOG_NONE;
    p->bEnablePsnr = 0;
    p->bEnableSsim = 0;
    p->sourceWidth = c->width;
    p->sourceHeight = c->height;
    p->internalCsp = X265_CSP_I420;
    p->fpsNum = c->fps;
    p->fpsDenom = 1;
    p->keyframeMax = c->keyint;
    // Closed GOPs, so every keyframe is an IDR a file can start on.
    p->bOpenGOP = 0;
    p->bRepeatHeaders = 1;
    p->bAnnexB = 1;
    p->vui.bEnableVideoSignalTypePresentFlag = 1;
    p->vui.bEnableVideoFullRangeFlag = 0;
    p->vui.bEnableColorDescriptionPresentFlag = 1;
    p->vui.colorPrimaries = 1;
    p->vui.transferCharacteristics = 1;
    p->vui.matrixCoeffs = 1;
    switch (c->rc) {
    case 0:
        p->rc.rateControlMode = X265_RC_ABR;
        p->rc.bitrate = c->kbps;
        p->rc.vbvMaxBitrate = c->kbps;
        p->rc.vbvBufferSize = c->buffer_ms ? (int)((int64_t)c->kbps * c->buffer_ms / 1000) : c->kbps;
        break;
    case 1:
        p->rc.rateControlMode = X265_RC_ABR;
        p->rc.bitrate = c->kbps;
        p->rc.vbvMaxBitrate = c->max_kbps;
        p->rc.vbvBufferSize = c->max_kbps * 2;
        break;
    case 2:
        p->rc.rateControlMode = X265_RC_CRF;
        p->rc.rfConstant = c->crf;
        break;
    default:
        p->rc.rateControlMode = X265_RC_CQP;
        p->rc.qp = c->qp;
        break;
    }
    if (x265_param_apply_profile(p, "main") < 0) {
        x265_param_free(p);
        return NULL;
    }
    tc_x265 *h = calloc(1, sizeof *h);
    if (!h) {
        x265_param_free(p);
        return NULL;
    }
    h->width = c->width;
    h->height = c->height;
    h->encoder = x265_encoder_open(p);
    h->in = x265_picture_alloc();
    h->out = x265_picture_alloc();
    size_t chroma = (size_t)(c->width / 2) * (c->height / 2);
    h->u = malloc(chroma);
    h->v = malloc(chroma);
    if (h->encoder && h->in && h->out && h->u && h->v)
        x265_picture_init(p, h->in);
    x265_param_free(p);
    if (!h->encoder || !h->in || !h->out || !h->u || !h->v) {
        tc_x265_close(h);
        return NULL;
    }
    return h;
}

// Encodes one NV12 frame, or drains a delayed one when `y` is NULL.
// Returns 1 with a packet, 0 without, -1 on error. The packet lives until the next call.
int tc_x265_encode(tc_x265 *h, const uint8_t *y, int y_stride, const uint8_t *uv, int uv_stride, int64_t pts,
                   tc_x265_packet *packet) {
    x265_picture *in = NULL;
    if (y) {
        int cw = h->width / 2, ch = h->height / 2;
        for (int row = 0; row < ch; row++) {
            const uint8_t *src = uv + (size_t)row * uv_stride;
            uint8_t *u = h->u + (size_t)row * cw, *v = h->v + (size_t)row * cw;
            for (int x = 0; x < cw; x++) {
                u[x] = src[2 * x];
                v[x] = src[2 * x + 1];
            }
        }
        h->in->planes[0] = (void *)y;
        h->in->stride[0] = y_stride;
        h->in->planes[1] = h->u;
        h->in->stride[1] = cw;
        h->in->planes[2] = h->v;
        h->in->stride[2] = cw;
        h->in->pts = pts;
        in = h->in;
    }
    x265_nal *nals;
    uint32_t count;
    int result = x265_encoder_encode(h->encoder, &nals, &count, in, h->out);
    if (result < 0)
        return -1;
    if (result == 0 || count == 0)
        return 0;
    // All NAL payloads of one call are contiguous.
    int size = 0;
    for (uint32_t i = 0; i < count; i++)
        size += nals[i].sizeBytes;
    packet->data = nals[0].payload;
    packet->size = size;
    packet->pts = h->out->pts;
    packet->dts = h->out->dts;
    packet->key = h->out->sliceType == X265_TYPE_IDR;
    return 1;
}

// x265 has no delayed-frame count; draining stops when encode returns 0.
void tc_x265_close(tc_x265 *h) {
    if (!h)
        return;
    if (h->encoder)
        x265_encoder_close(h->encoder);
    if (h->in)
        x265_picture_free(h->in);
    if (h->out)
        x265_picture_free(h->out);
    free(h->u);
    free(h->v);
    free(h);
}
