/* NVENC on a D3D11 device. */

#include <stdio.h>
#include <string.h>
#include <windows.h>
#include "nvEncodeAPI.h"

typedef NVENCSTATUS(NVENCAPI *create_fn)(NV_ENCODE_API_FUNCTION_LIST *);
typedef NVENCSTATUS(NVENCAPI *version_fn)(uint32_t *);

enum { TC_H264, TC_HEVC, TC_AV1 };
enum { TC_CBR, TC_VBR, TC_CQ, TC_CQP, TC_LOSSLESS };

typedef struct {
    int codec;
    uint32_t width, height, fps, keyint;
    int mode;
    uint32_t kbps, max_kbps;
    /* Target quality for TC_CQ, quantizer for TC_CQP, on the codec's scale. */
    uint32_t quality;
    /* P1-P7; lookahead frames; spatial AQ strength (0 off); temporal AQ. */
    uint32_t preset, lookahead, spatial_aq, temporal_aq;
    /* VBV of a constant bitrate in milliseconds, 0 for the default. */
    uint32_t cbr_buffer_ms;
} tc_nvenc_config;

/* Called per packet in decode order, then once per input slot free again. */
typedef void (*tc_nvenc_packet)(void *user, const uint8_t *data, uint32_t size, int64_t pts, int key);
typedef void (*tc_nvenc_free)(void *user, int slot);

#define MAX_SLOTS 48
#define LAG 2

typedef struct {
    NV_ENCODE_API_FUNCTION_LIST api;
    void *session;
    NV_ENC_REGISTERED_PTR registered[MAX_SLOTS];
    NV_ENC_OUTPUT_PTR bitstream[MAX_SLOTS];
    NV_ENC_INPUT_PTR mapped[MAX_SLOTS];
    int slot_of[MAX_SLOTS];
    int slots;
    uint32_t width, height;
    /* How many frames behind a packet is read: by then NVENC is done with it. */
    uint64_t delay;
    /* Submitted and collected frames; each owns bitstream[n % slots]. */
    uint64_t sent, got;
} tc_nvenc;

static HMODULE library(void) {
    static HMODULE lib;
    if (!lib) lib = LoadLibraryA("nvEncodeAPI64.dll");
    return lib;
}

static void fail(char *err, const char *what, NVENCSTATUS status, tc_nvenc *e) {
    const char *detail = e && e->session && e->api.nvEncGetLastErrorString ? e->api.nvEncGetLastErrorString(e->session) : "";
    snprintf(err, 256, "%s failed (%d) %s", what, (int)status, detail ? detail : "");
}

void tc_nvenc_close(tc_nvenc *e) {
    if (!e) return;
    if (e->session) {
        for (int i = 0; i < MAX_SLOTS; i++) {
            if (e->mapped[i]) e->api.nvEncUnmapInputResource(e->session, e->mapped[i]);
            if (e->registered[i]) e->api.nvEncUnregisterResource(e->session, e->registered[i]);
            if (e->bitstream[i]) e->api.nvEncDestroyBitstreamBuffer(e->session, e->bitstream[i]);
        }
        e->api.nvEncDestroyEncoder(e->session);
    }
    free(e);
}

/* Starts a session. `reorder` is the B-frame delay in frames; `held` how many
   frames NVENC may hold at once, which the input textures must outnumber. */
int tc_nvenc_open(void *device, const tc_nvenc_config *c, uint32_t *reorder, uint32_t *held, tc_nvenc **out, char *err) {
    *out = NULL;
    HMODULE lib = library();
    if (!lib) { snprintf(err, 256, "no NVIDIA encoder driver"); return -1; }
    version_fn max_version = (version_fn)GetProcAddress(lib, "NvEncodeAPIGetMaxSupportedVersion");
    create_fn create = (create_fn)GetProcAddress(lib, "NvEncodeAPICreateInstance");
    uint32_t version = 0;
    if (!max_version || !create || max_version(&version) != NV_ENC_SUCCESS
        || version < ((NVENCAPI_MAJOR_VERSION << 4) | NVENCAPI_MINOR_VERSION)) {
        snprintf(err, 256, "the NVIDIA driver is too old for NVENC API %d.%d", NVENCAPI_MAJOR_VERSION, NVENCAPI_MINOR_VERSION);
        return -1;
    }
    tc_nvenc *e = calloc(1, sizeof *e);
    if (!e) return -1;
    e->api.version = NV_ENCODE_API_FUNCTION_LIST_VER;
    NVENCSTATUS s = create(&e->api);
    if (s != NV_ENC_SUCCESS) { fail(err, "Loading NVENC", s, NULL); free(e); return -1; }

    NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS open = { 0 };
    open.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
    open.deviceType = NV_ENC_DEVICE_TYPE_DIRECTX;
    open.device = device;
    open.apiVersion = NVENCAPI_VERSION;
    s = e->api.nvEncOpenEncodeSessionEx(&open, &e->session);
    if (s != NV_ENC_SUCCESS) { fail(err, "Opening an NVENC session", s, NULL); e->session = NULL; tc_nvenc_close(e); return -1; }

    GUID codec = c->codec == TC_H264 ? NV_ENC_CODEC_H264_GUID : c->codec == TC_HEVC ? NV_ENC_CODEC_HEVC_GUID : NV_ENC_CODEC_AV1_GUID;
    NV_ENC_PRESET_CONFIG preset = { 0 };
    preset.version = NV_ENC_PRESET_CONFIG_VER;
    preset.presetCfg.version = NV_ENC_CONFIG_VER;
    /* Lossless is a tuning of its own; for AV1 it's not supported. */
    NV_ENC_TUNING_INFO tuning = c->mode == TC_LOSSLESS && c->codec != TC_AV1 ? NV_ENC_TUNING_INFO_LOSSLESS : NV_ENC_TUNING_INFO_HIGH_QUALITY;
    static const GUID *presets[] = { &NV_ENC_PRESET_P1_GUID, &NV_ENC_PRESET_P2_GUID, &NV_ENC_PRESET_P3_GUID, &NV_ENC_PRESET_P4_GUID, &NV_ENC_PRESET_P5_GUID, &NV_ENC_PRESET_P6_GUID, &NV_ENC_PRESET_P7_GUID };
    GUID presetGuid = *presets[c->preset >= 1 && c->preset <= 7 ? c->preset - 1 : 3];
    s = e->api.nvEncGetEncodePresetConfigEx(e->session, codec, presetGuid, tuning, &preset);
    if (s != NV_ENC_SUCCESS) { fail(err, "Reading the NVENC preset", s, e); tc_nvenc_close(e); return -1; }
    NV_ENC_CONFIG cfg = preset.presetCfg;
    cfg.version = NV_ENC_CONFIG_VER;
    cfg.gopLength = c->keyint;

    NV_ENC_RC_PARAMS *rc = &cfg.rcParams;
    /* One pass; the preset's second pass costs speed. */
    rc->multiPass = NV_ENC_MULTI_PASS_DISABLED;
    if (c->spatial_aq) { rc->enableAQ = 1; rc->aqStrength = c->spatial_aq; }
    rc->enableTemporalAQ = c->temporal_aq != 0;
    if (c->lookahead) {
        /* The depth and the B-frames share 31 frames. */
        uint32_t room = 31 - (cfg.frameIntervalP > 1 ? cfg.frameIntervalP - 1 : 0);
        rc->enableLookahead = 1;
        rc->lookaheadDepth = (uint16_t)(c->lookahead < room ? c->lookahead : room);
    }
    uint32_t qmax = c->codec == TC_AV1 ? 255 : 51;
    switch (c->mode) {
    case TC_CBR:
        rc->rateControlMode = NV_ENC_PARAMS_RC_CBR;
        rc->averageBitRate = c->kbps * 1000;
        break;
    case TC_VBR:
    case TC_CQ:
        rc->rateControlMode = NV_ENC_PARAMS_RC_VBR;
        rc->maxBitRate = c->max_kbps * 1000;
        if (c->mode == TC_CQ) {
            /* The quality and the ceiling rule, not an average. */
            rc->targetQuality = (uint8_t)(c->quality > qmax ? qmax : c->quality);
        } else {
            rc->averageBitRate = c->kbps * 1000;
        }
        /* Rate control starts at QP 26, intra and B-frames offset as below. */
        rc->enableInitialRCQP = 1;
        rc->initialRCQP.qpInterP = 26;
        rc->initialRCQP.qpIntra = (uint32_t)(26 * 0.8 + 0.5);
        rc->initialRCQP.qpInterB = (uint32_t)(26 * 1.25 + 1.25 + 0.5);
        break;
    case TC_LOSSLESS:
        /* AV1 has no lossless mode here and refuses QP 0; 1 is the finest it takes. */
        rc->rateControlMode = NV_ENC_PARAMS_RC_CONSTQP;
        rc->constQP.qpInterP = rc->constQP.qpIntra = rc->constQP.qpInterB = c->codec == TC_AV1 ? 1 : 0;
        break;
    default: {
        /* Intra frames a little better and B-frames a little worse. */
        uint32_t q = c->quality > qmax ? qmax : c->quality;
        uint32_t i = (uint32_t)(q * 0.8 + 0.5), b = (uint32_t)(q * 1.25 + 1.25 + 0.5);
        rc->rateControlMode = NV_ENC_PARAMS_RC_CONSTQP;
        rc->constQP.qpInterP = q;
        rc->constQP.qpIntra = i > qmax ? qmax : i;
        rc->constQP.qpInterB = b > qmax ? qmax : b;
    }
    }
    /* Two seconds of VBV. */
    if (rc->averageBitRate) rc->vbvBufferSize = rc->averageBitRate * 2;
    if (c->mode == TC_CBR && c->cbr_buffer_ms)
        rc->vbvBufferSize = (uint32_t)((uint64_t)rc->averageBitRate * c->cbr_buffer_ms / 1000);

    /* Constant bitrate pads up to its rate. */
    uint32_t cbr = c->mode == TC_CBR;
    if (c->codec == TC_H264) {
        NV_ENC_CONFIG_H264 *h = &cfg.encodeCodecConfig.h264Config;
        h->idrPeriod = c->keyint;
        h->repeatSPSPPS = 1;
        h->outputPictureTimingSEI = 1;
        h->outputBufferingPeriodSEI = cbr;
        h->enableFillerDataInsertion = cbr;
        if (c->mode == TC_LOSSLESS) {
            /* H.264 is lossless only in the High 4:4:4 profile, with the transform bypassed. */
            cfg.profileGUID = NV_ENC_H264_PROFILE_HIGH_444_GUID;
            h->qpPrimeYZeroTransformBypassFlag = 1;
        }
        NV_ENC_CONFIG_H264_VUI_PARAMETERS *vui = &h->h264VUIParameters;
        vui->videoSignalTypePresentFlag = 1;
        vui->videoFormat = NV_ENC_VUI_VIDEO_FORMAT_UNSPECIFIED;
        vui->colourDescriptionPresentFlag = 1;
        vui->colourPrimaries = NV_ENC_VUI_COLOR_PRIMARIES_BT709;
        vui->transferCharacteristics = NV_ENC_VUI_TRANSFER_CHARACTERISTIC_BT709;
        vui->colourMatrix = NV_ENC_VUI_MATRIX_COEFFS_BT709;
    } else if (c->codec == TC_HEVC) {
        NV_ENC_CONFIG_HEVC *h = &cfg.encodeCodecConfig.hevcConfig;
        h->idrPeriod = c->keyint;
        h->repeatSPSPPS = 1;
        h->outputPictureTimingSEI = 1;
        h->outputBufferingPeriodSEI = cbr;
        h->enableFillerDataInsertion = cbr;
        NV_ENC_CONFIG_HEVC_VUI_PARAMETERS *vui = &h->hevcVUIParameters;
        vui->videoSignalTypePresentFlag = 1;
        vui->videoFormat = NV_ENC_VUI_VIDEO_FORMAT_UNSPECIFIED;
        vui->colourDescriptionPresentFlag = 1;
        vui->colourPrimaries = NV_ENC_VUI_COLOR_PRIMARIES_BT709;
        vui->transferCharacteristics = NV_ENC_VUI_TRANSFER_CHARACTERISTIC_BT709;
        vui->colourMatrix = NV_ENC_VUI_MATRIX_COEFFS_BT709;
    } else {
        NV_ENC_CONFIG_AV1 *a = &cfg.encodeCodecConfig.av1Config;
        a->idrPeriod = c->keyint;
        a->repeatSeqHdr = 1;
        a->enableBitstreamPadding = cbr;
        a->colorPrimaries = NV_ENC_VUI_COLOR_PRIMARIES_BT709;
        a->transferCharacteristics = NV_ENC_VUI_TRANSFER_CHARACTERISTIC_BT709;
        a->matrixCoefficients = NV_ENC_VUI_MATRIX_COEFFS_BT709;
        a->colorRange = 0;
    }

    NV_ENC_INITIALIZE_PARAMS init = { 0 };
    init.version = NV_ENC_INITIALIZE_PARAMS_VER;
    init.encodeGUID = codec;
    init.presetGUID = presetGuid;
    init.tuningInfo = tuning;
    init.encodeWidth = init.maxEncodeWidth = init.darWidth = c->width;
    init.encodeHeight = init.maxEncodeHeight = init.darHeight = c->height;
    init.frameRateNum = c->fps;
    init.frameRateDen = 1;
    init.enablePTD = 1;
    init.encodeConfig = &cfg;
    s = e->api.nvEncInitializeEncoder(e->session, &init);
    if (s != NV_ENC_SUCCESS) { fail(err, "Starting NVENC", s, e); tc_nvenc_close(e); return -1; }
    *reorder = cfg.frameIntervalP > 1 ? cfg.frameIntervalP - 1 : 0;
    /* B-frames and lookahead keep frames back; LAG more leave the GPU time to finish. */
    uint32_t lookahead = cfg.rcParams.enableLookahead ? cfg.rcParams.lookaheadDepth : 0;
    *held = (cfg.frameIntervalP ? cfg.frameIntervalP : 1) + lookahead + LAG;
    e->delay = *held - 1;
    e->width = c->width;
    e->height = c->height;
    *out = e;
    return 0;
}

/* Registers the input textures and makes an output for each. */
int tc_nvenc_register(tc_nvenc *e, void *const *textures, int count, char *err) {
    if (count > MAX_SLOTS || (uint64_t)count <= e->delay) { snprintf(err, 256, "%d input textures don't fit NVENC", count); return -1; }
    NVENCSTATUS s;
    e->slots = count;
    for (int i = 0; i < count; i++) {
        NV_ENC_REGISTER_RESOURCE reg = { 0 };
        reg.version = NV_ENC_REGISTER_RESOURCE_VER;
        reg.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_DIRECTX;
        reg.width = e->width;
        reg.height = e->height;
        reg.resourceToRegister = textures[i];
        reg.bufferFormat = NV_ENC_BUFFER_FORMAT_NV12;
        reg.bufferUsage = NV_ENC_INPUT_IMAGE;
        s = e->api.nvEncRegisterResource(e->session, &reg);
        if (s != NV_ENC_SUCCESS) { fail(err, "Registering an NVENC input", s, e); return -1; }
        e->registered[i] = reg.registeredResource;

        NV_ENC_CREATE_BITSTREAM_BUFFER buf = { 0 };
        buf.version = NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
        s = e->api.nvEncCreateBitstreamBuffer(e->session, &buf);
        if (s != NV_ENC_SUCCESS) { fail(err, "Creating an NVENC output", s, e); return -1; }
        e->bitstream[i] = buf.bitstreamBuffer;
    }
    return 0;
}

/* Hands out the packets at least `lag` frames old and frees the inputs behind
   them. NVENC's sample reads them the same way. */
static int collect(tc_nvenc *e, uint64_t lag, tc_nvenc_packet packet, tc_nvenc_free done, void *user, char *err) {
    for (; e->got + lag < e->sent; e->got++) {
        int n = (int)(e->got % e->slots);
        NV_ENC_LOCK_BITSTREAM lock = { 0 };
        lock.version = NV_ENC_LOCK_BITSTREAM_VER;
        lock.outputBitstream = e->bitstream[n];
        NVENCSTATUS s = e->api.nvEncLockBitstream(e->session, &lock);
        if (s != NV_ENC_SUCCESS) { fail(err, "Reading an NVENC packet", s, e); return -1; }
        packet(user, lock.bitstreamBufferPtr, lock.bitstreamSizeInBytes, (int64_t)lock.outputTimeStamp,
               lock.pictureType == NV_ENC_PIC_TYPE_IDR);
        e->api.nvEncUnlockBitstream(e->session, e->bitstream[n]);
        if (e->mapped[n]) {
            e->api.nvEncUnmapInputResource(e->session, e->mapped[n]);
            e->mapped[n] = NULL;
            done(user, e->slot_of[n]);
        }
    }
    return 0;
}

/* Encodes the texture in `slot`, or with slot -1 flushes what's left. */
int tc_nvenc_encode(tc_nvenc *e, int slot, int64_t pts, tc_nvenc_packet packet, tc_nvenc_free done, void *user, char *err) {
    NV_ENC_PIC_PARAMS pic = { 0 };
    pic.version = NV_ENC_PIC_PARAMS_VER;
    if (slot < 0) {
        pic.encodePicFlags = NV_ENC_PIC_FLAG_EOS;
    } else {
        if (e->sent - e->got >= (uint64_t)e->slots) { snprintf(err, 256, "NVENC has no free output"); return -1; }
        int n = (int)(e->sent % e->slots);
        NV_ENC_MAP_INPUT_RESOURCE map = { 0 };
        map.version = NV_ENC_MAP_INPUT_RESOURCE_VER;
        map.registeredResource = e->registered[slot];
        NVENCSTATUS s = e->api.nvEncMapInputResource(e->session, &map);
        if (s != NV_ENC_SUCCESS) { fail(err, "Mapping an NVENC input", s, e); return -1; }
        e->mapped[n] = map.mappedResource;
        e->slot_of[n] = slot;
        pic.inputWidth = e->width;
        pic.inputHeight = e->height;
        pic.inputPitch = e->width;
        pic.inputBuffer = map.mappedResource;
        pic.bufferFmt = map.mappedBufferFmt;
        pic.outputBitstream = e->bitstream[n];
        pic.pictureStruct = NV_ENC_PIC_STRUCT_FRAME;
        pic.inputTimeStamp = (uint64_t)pts;
        e->sent++;
    }
    NVENCSTATUS s = e->api.nvEncEncodePicture(e->session, &pic);
    if (s != NV_ENC_SUCCESS && s != NV_ENC_ERR_NEED_MORE_INPUT) { fail(err, "Encoding with NVENC", s, e); return -1; }
    return collect(e, slot < 0 ? 0 : e->delay, packet, done, user, err);
}
