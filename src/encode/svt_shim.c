// A small C surface over SVT-AV1, matching the x264/x265 shims.

#include <stdarg.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "svt-av1/EbSvtAv1Enc.h"

typedef struct {
    int width, height, fps;
    int keyint;
    // SVT-AV1 enc_mode, 0 (slowest) to 13.
    int preset;
    // 0 CBR, 1 VBR, 2 CRF, 3 constant QP.
    int rc;
    int kbps, max_kbps;
    float crf;
    int qp;
    // Buffer of a constant bitrate in milliseconds, 0 for one second.
    int buffer_ms;
} tc_svt_config;

typedef struct {
    const uint8_t *data;
    int size;
    int64_t pts, dts;
    int key;
} tc_svt_packet;

typedef struct {
    EbComponentType *encoder;
    EbSvtAv1EncConfiguration config;
    int width, height;
    int low_delay;
    int flushing, done;
    uint8_t *u, *v;
    // The sequence header, for keyframes that come without one.
    uint8_t *header;
    uint32_t header_size;
    // The packet handed out last, released on the next call.
    EbBufferHeaderType *out;
    uint8_t *joined;
    size_t joined_cap;
} tc_svt;

void tc_svt_close(tc_svt *h);

// The library logs to stderr by default; a recorder has no console to show it.
static void quiet(void *context, SvtAv1LogLevel level, const char *tag, const char *format, va_list args) {
    (void)context, (void)level, (void)tag, (void)format, (void)args;
}

tc_svt *tc_svt_open(const tc_svt_config *c) {
    svt_av1_set_log_callback(quiet, NULL);
    tc_svt *h = calloc(1, sizeof *h);
    if (!h)
        return NULL;
    h->width = c->width;
    h->height = c->height;
    if (svt_av1_enc_init_handle(&h->encoder, &h->config) != EB_ErrorNone) {
        free(h);
        return NULL;
    }
    EbSvtAv1EncConfiguration *p = &h->config;
    p->enc_mode = (int8_t)c->preset;
    p->source_width = c->width;
    p->source_height = c->height;
    p->frame_rate_numerator = c->fps;
    p->frame_rate_denominator = 1;
    p->encoder_bit_depth = 8;
    p->intra_period_length = c->keyint - 1;
    // Closed GOPs, so every keyframe is one a file can start on.
    p->intra_refresh_type = SVT_AV1_KF_REFRESH;
    p->color_primaries = EB_CICP_CP_BT_709;
    p->transfer_characteristics = EB_CICP_TC_BT_709;
    p->matrix_coefficients = EB_CICP_MC_BT_709;
    p->color_range = EB_CR_STUDIO_RANGE;
    switch (c->rc) {
    case 0:
        // CBR needs the low-delay structure.
        p->rate_control_mode = SVT_AV1_RC_MODE_CBR;
        p->pred_structure = LOW_DELAY;
        p->target_bit_rate = (uint32_t)c->kbps * 1000;
        if (c->buffer_ms) {
            // The starting and optimal levels must stay below the maximum.
            p->maximum_buffer_size_ms = c->buffer_ms;
            p->starting_buffer_level_ms = p->optimal_buffer_level_ms = c->buffer_ms * 6 / 10;
        }
        h->low_delay = 1;
        break;
    case 1:
        p->rate_control_mode = SVT_AV1_RC_MODE_VBR;
        // SVT-AV1 takes a peak only in CRF mode.
        p->target_bit_rate = (uint32_t)c->kbps * 1000;
        break;
    case 2:
        p->rate_control_mode = SVT_AV1_RC_MODE_CQP_OR_CRF;
        p->qp = (uint32_t)(c->crf + 0.5f);
        break;
    default:
        p->rate_control_mode = SVT_AV1_RC_MODE_CQP_OR_CRF;
        p->aq_mode = 0;
        p->qp = c->qp;
        break;
    }
    size_t chroma = (size_t)(c->width / 2) * (c->height / 2);
    h->u = malloc(chroma);
    h->v = malloc(chroma);
    if (!h->u || !h->v || svt_av1_enc_set_parameter(h->encoder, p) != EB_ErrorNone ||
        svt_av1_enc_init(h->encoder) != EB_ErrorNone) {
        tc_svt_close(h);
        return NULL;
    }
    EbBufferHeaderType *header = NULL;
    if (svt_av1_enc_stream_header(h->encoder, &header) == EB_ErrorNone && header) {
        h->header = malloc(header->n_filled_len);
        if (h->header) {
            memcpy(h->header, header->p_buffer, header->n_filled_len);
            h->header_size = header->n_filled_len;
        }
        svt_av1_enc_stream_header_release(header);
    }
    return h;
}

static void release_out(tc_svt *h) {
    if (h->out) {
        svt_av1_enc_release_out_buffer(&h->out);
        h->out = NULL;
    }
}

// True when the first OBU after any temporal delimiter is a sequence header.
static int starts_with_header(const uint8_t *data, uint32_t size) {
    uint32_t at = 0;
    while (at < size) {
        int type = (data[at] >> 3) & 15;
        int has_ext = (data[at] >> 2) & 1;
        if (type != 2)
            return type == 1;
        // A temporal delimiter has a size field of zero.
        at += 1 + has_ext + 1;
    }
    return 0;
}

// `send_done` tells SVT all input is in, which makes the call wait for output.
static int take(tc_svt *h, int send_done, tc_svt_packet *packet) {
    release_out(h);
    if (h->done)
        return 0;
    EbErrorType result = svt_av1_enc_get_packet(h->encoder, &h->out, (uint8_t)send_done);
    if (result == EB_NoErrorEmptyQueue)
        return 0;
    if (result != EB_ErrorNone || !h->out)
        return -1;
    if (h->out->flags & EB_BUFFERFLAG_EOS)
        h->done = 1;
    if (h->out->n_filled_len == 0)
        return h->done ? 0 : take(h, send_done, packet);
    const uint8_t *data = h->out->p_buffer;
    uint32_t size = h->out->n_filled_len;
    int key = h->out->pic_type == EB_AV1_KEY_PICTURE;
    if (key && h->header && !starts_with_header(data, size)) {
        size_t need = (size_t)h->header_size + size;
        if (need > h->joined_cap) {
            uint8_t *grown = realloc(h->joined, need);
            if (!grown)
                return -1;
            h->joined = grown;
            h->joined_cap = need;
        }
        memcpy(h->joined, h->header, h->header_size);
        memcpy(h->joined + h->header_size, data, size);
        data = h->joined;
        size = (uint32_t)need;
    }
    packet->data = data;
    packet->size = (int)size;
    // AV1 samples are presentation-ordered temporal units.
    packet->pts = h->out->pts;
    packet->dts = h->out->pts;
    packet->key = key;
    return 1;
}

// Sends one NV12 frame and returns a packet if one is ready, or, with `y` NULL,
// drains: ends the stream on the first call, then returns the remaining packets.
// Returns 1 with a packet, 0 without, -1 on error. The packet lives until the next call.
int tc_svt_encode(tc_svt *h, const uint8_t *y, int y_stride, const uint8_t *uv, int uv_stride, int64_t pts,
                  tc_svt_packet *packet) {
    if (!y) {
        if (!h->flushing) {
            h->flushing = 1;
            EbBufferHeaderType eos = {0};
            eos.size = sizeof eos;
            eos.flags = EB_BUFFERFLAG_EOS;
            eos.pic_type = EB_AV1_INVALID_PICTURE;
            if (svt_av1_enc_send_picture(h->encoder, &eos) != EB_ErrorNone)
                return -1;
        }
        return take(h, 1, packet);
    }
    int cw = h->width / 2, ch = h->height / 2;
    for (int row = 0; row < ch; row++) {
        const uint8_t *src = uv + (size_t)row * uv_stride;
        uint8_t *u = h->u + (size_t)row * cw, *v = h->v + (size_t)row * cw;
        for (int x = 0; x < cw; x++) {
            u[x] = src[2 * x];
            v[x] = src[2 * x + 1];
        }
    }
    EbSvtIOFormat planes = {0};
    planes.luma = (uint8_t *)y;
    planes.cb = h->u;
    planes.cr = h->v;
    planes.y_stride = (uint32_t)y_stride;
    planes.cb_stride = (uint32_t)cw;
    planes.cr_stride = (uint32_t)cw;
    EbBufferHeaderType in = {0};
    in.size = sizeof in;
    in.p_buffer = (uint8_t *)&planes;
    in.n_filled_len = (uint32_t)(y_stride * h->height + 2 * cw * ch);
    in.pts = pts;
    in.pic_type = EB_AV1_INVALID_PICTURE;
    EbErrorType sent = svt_av1_enc_send_picture(h->encoder, &in);
    if (sent != EB_ErrorNone && sent != EB_NoErrorFrameSkipped)
        return -1;
    // In low delay this waits for the frame's one packet; otherwise it doesn't wait.
    return take(h, 0, packet);
}

// Another ready packet after an encode call, without waiting.
int tc_svt_poll(tc_svt *h, tc_svt_packet *packet) {
    if (h->low_delay || h->flushing)
        return 0;
    return take(h, 0, packet);
}

void tc_svt_close(tc_svt *h) {
    if (!h)
        return;
    release_out(h);
    if (h->encoder) {
        svt_av1_enc_deinit(h->encoder);
        svt_av1_enc_deinit_handle(h->encoder);
    }
    free(h->u);
    free(h->v);
    free(h->header);
    free(h->joined);
    free(h);
}
