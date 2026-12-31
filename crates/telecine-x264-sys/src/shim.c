// A small C surface over x264, so Rust never mirrors x264_param_t's layout.

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "x264.h"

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
} tc_x264_config;

typedef struct {
    const uint8_t *data;
    int size;
    int64_t pts, dts;
    int key;
} tc_x264_packet;

typedef struct {
    x264_t *encoder;
    x264_picture_t in, out;
} tc_x264;

tc_x264 *tc_x264_open(const tc_x264_config *c) {
    x264_param_t p;
    if (x264_param_default_preset(&p, c->preset, c->tune) < 0)
        return NULL;
    p.i_log_level = X264_LOG_NONE;
    p.i_width = c->width;
    p.i_height = c->height;
    p.i_csp = X264_CSP_NV12;
    p.i_fps_num = c->fps;
    p.i_fps_den = 1;
    // Timestamps are 100 ns ticks.
    p.i_timebase_num = 1;
    p.i_timebase_den = 10000000;
    p.b_vfr_input = 0;
    p.i_keyint_max = c->keyint;
    p.b_repeat_headers = 1;
    p.b_annexb = 1;
    p.vui.b_fullrange = 0;
    p.vui.i_colorprim = 1;
    p.vui.i_transfer = 1;
    p.vui.i_colmatrix = 1;
    switch (c->rc) {
    case 0:
        p.rc.i_rc_method = X264_RC_ABR;
        p.rc.i_bitrate = c->kbps;
        p.rc.i_vbv_max_bitrate = c->kbps;
        p.rc.i_vbv_buffer_size = c->buffer_ms ? (int)((int64_t)c->kbps * c->buffer_ms / 1000) : c->kbps;
        break;
    case 1:
        p.rc.i_rc_method = X264_RC_ABR;
        p.rc.i_bitrate = c->kbps;
        p.rc.i_vbv_max_bitrate = c->max_kbps;
        p.rc.i_vbv_buffer_size = c->max_kbps * 2;
        break;
    case 2:
        p.rc.i_rc_method = X264_RC_CRF;
        p.rc.f_rf_constant = c->crf;
        break;
    default:
        p.rc.i_rc_method = X264_RC_CQP;
        p.rc.i_qp_constant = c->qp;
        break;
    }
    if (x264_param_apply_profile(&p, "high") < 0)
        return NULL;
    tc_x264 *h = calloc(1, sizeof *h);
    if (!h)
        return NULL;
    h->encoder = x264_encoder_open(&p);
    if (!h->encoder) {
        free(h);
        return NULL;
    }
    x264_picture_init(&h->in);
    h->in.img.i_csp = X264_CSP_NV12;
    h->in.img.i_plane = 2;
    return h;
}

// Encodes one NV12 frame, or drains a delayed one when `y` is NULL.
// Returns 1 with a packet, 0 without, -1 on error. The packet lives until the next call.
int tc_x264_encode(tc_x264 *h, const uint8_t *y, int y_stride, const uint8_t *uv, int uv_stride, int64_t pts,
                   tc_x264_packet *packet) {
    x264_nal_t *nals;
    int count;
    x264_picture_t *in = NULL;
    if (y) {
        h->in.img.plane[0] = (uint8_t *)y;
        h->in.img.i_stride[0] = y_stride;
        h->in.img.plane[1] = (uint8_t *)uv;
        h->in.img.i_stride[1] = uv_stride;
        h->in.i_pts = pts;
        in = &h->in;
    }
    int size = x264_encoder_encode(h->encoder, &nals, &count, in, &h->out);
    if (size < 0)
        return -1;
    if (size == 0)
        return 0;
    // All NAL payloads of one call are contiguous.
    packet->data = nals[0].p_payload;
    packet->size = size;
    packet->pts = h->out.i_pts;
    packet->dts = h->out.i_dts;
    packet->key = h->out.b_keyframe;
    return 1;
}

int tc_x264_delayed(tc_x264 *h) {
    return x264_encoder_delayed_frames(h->encoder);
}

void tc_x264_close(tc_x264 *h) {
    if (!h)
        return;
    x264_encoder_close(h->encoder);
    free(h);
}
