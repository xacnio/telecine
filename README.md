# telecine

> [!WARNING]
> telecine is still in development. Its API can change between versions, and
> parts of it, macOS above all, have not run on real hardware yet. See
> [What's missing](#whats-missing).

Screen, window and audio recording with GPU encoding, muxing, replay buffers,
RTMP streaming and export, in one Rust crate. Windows has all of it. macOS and
Linux have most of it, with fewer recording controls; [What's missing](#whats-missing)
lists every gap.

- **Recording**: a monitor, a window or part of either, kept on the GPU from capture to encoder.
- **Encoding**: H.264, HEVC and AV1 on NVIDIA, AMD and Intel GPUs or on the CPU; VP8 and VP9 on the CPU with encoders of its own.
- **Audio**: system sound, one app, microphones, each as its own track or mixed;
  AAC (HE-AAC v2 included), MP3, Opus, Vorbis, FLAC, ALAC, AC-3, E-AC-3 and some DTS ([gaps](#whats-missing)) decoded, and AAC (HE-AAC v2 included), MP3 and FLAC encoded, by code of its own on every system.
- **Files**: MP4, MOV, Matroska, WebM and MPEG-TS that stay playable after a crash.
- **Replay buffer**: keep the last N seconds and save them at any time.
- **Live streaming**: RTMP and RTMPS, with reconnects.
- **Editing and export**: cut, crop, scale, watermark, join, repair, thumbnails, GIFs.
- **Video decoding**: H.264, HEVC, VP9 and AV1 on the GPU (D3D11, NVDEC, VA-API, VideoToolbox),
  MPEG-2 and VP8 too on D3D11 and VA-API (and MPEG-1 on D3D11, MPEG-2 and ProRes on VideoToolbox), and on the CPU: H.264 (Extended to High 4:4:4, 10-bit and interlaced included), HEVC (range extensions included),
  VP8, VP9, AV1, MPEG-1, MPEG-2, ProRes and Motion JPEG with decoders of its own.
- **Pictures**: open and save JPEG, PNG, WebP, JPEG XL, HEIC, AVIF, TIFF and more, with codecs of its own
  for most; animated GIF, WebP, APNG and JPEG XL, and converting between them.
- **Playback**: read, decode and play files and live streams (HLS, DASH).
- **Command line**: a `telecine` program to probe, convert, record and play files.

## Platform support

| | Windows | macOS | Linux |
|---|---|---|---|
| Status | Complete, tested on real hardware | Most features ([gaps](#whats-missing)); built and checked, not run on a Mac yet | Most features ([gaps](#whats-missing)); tested in containers, recording not run on a real desktop yet |
| System | Windows 10 1903 or later | macOS 12.3 or later | X11, or Wayland through the desktop portal |
| Capture | Monitor, window (client area or whole, with its pop-ups or without), fixed area of either | Display, part of one, window (client area or whole, with its menus or without) | Monitor, part of one, window (client area or whole, with its pop-ups or without); under Wayland the one picked in the screen sharing dialog |
| Video encoding | NVENC, Media Foundation (AMD, Intel), x264, x265, SVT-AV1; CPU: VP8, VP9 | VideoToolbox: H.264, HEVC; CPU: VP8, VP9 | VA-API: H.264, HEVC, AV1; CPU: x264, x265, SVT-AV1, VP8, VP9 |
| Audio capture | System, one process, all but one process, any playback device, microphones | The same; system sound and processes need macOS 13, a playback device macOS 14.2 | The same, from PulseAudio or PipeWire |
| Audio tracks while recording | One per source, mixed or both; volume, mute, noise suppression, delay; volume and mute change live | The same | The same |
| Live capture controls | Pause, move the area, cover picture, freeze, restart capture, snapshots | The same | The same |
| Audio codecs | AAC, HE-AAC, HE-AAC v2, Opus, MP3, FLAC | AAC, HE-AAC, HE-AAC v2, Opus, MP3, FLAC | AAC, HE-AAC, HE-AAC v2, Opus, MP3, FLAC |
| Files, replay buffer, streaming | Yes | Yes | Yes |
| Reading containers, copying packets, join, repair, subtitles | Yes | Yes | Yes |
| Decoding ([video](#video-decoding); audio: AAC, MP3, MP2, Opus, Vorbis, FLAC, ALAC, AC-3, E-AC-3, some DTS, PCM) | Yes: D3D11, the CPU; Media Foundation for files the demuxer doesn't read | Yes: VideoToolbox, the CPU | Yes: NVDEC, VA-API, the CPU |
| Export | Yes | Yes: VideoToolbox, SVT-AV1, VP8, VP9 | Yes: VA-API H.264, HEVC and AV1, x264, x265, SVT-AV1, VP8, VP9 |
| Pictures, animations | Yes | Yes: ImageIO, and codecs of its own for PNG, WebP, GIF, JPEG XL, JPEG XR | Yes, codecs of its own, HEIC and AVIF through the video decoders, camera raw through LibRaw |
| Thumbnails, sheets, GIFs and WebPs from videos, waveforms | Yes | Yes | Yes |
| Player (`telecine play`) | Yes: D3D11, WASAPI | Yes: AppKit, AudioUnit (not run on a Mac yet) | Yes: Wayland or X11, PulseAudio |

On Linux, H.264, HEVC and AV1 are encoded on the GPU through VA-API (Intel,
AMD and others with a VA-API driver) where the driver has an encoder for the
codec. Without one, or without VA-API, they need the `x264`, `x265` or
`svt-av1` feature. Opus sound needs the `opus` feature
(on by default); AAC, MP3 and FLAC need none.

## What's missing

**On macOS and Linux, compared with Windows**

- There is no public way to raise a process's GPU scheduling priority, so
  `gpu_priority` raises the recording threads' CPU priority instead (on Linux
  only with `CAP_SYS_NICE` or a high enough `RLIMIT_NICE`).
- macOS finds a window's client area by cutting the system's standard title
  bar height off its top: an app that draws into its title bar loses that
  strip. Under Wayland a window picked in the dialog comes as the desktop
  draws it, so the client area and secondary windows settings don't apply.
- macOS encodes only H.264 and HEVC on the GPU; AV1 needs the `svt-av1`
  feature.
- Linux needs LibRaw installed for camera raw.
- AVIF pictures saved with the crate's own AV1 encoder (where no GPU
  encoder or SVT-AV1 takes them) are 8-bit 4:2:0 and take a few seconds for
  12 megapixels on 16 threads, several times SVT-AV1's time.
- ASF files (WMV, WMA) aren't read: the format's specification may not be
  used for open-source code. Neither are video codecs the crate doesn't
  decode (MPEG-4 Part 2, VC-1, WMV, H.263 and VP6 in FLV) nor Speex and
  Nellymoser sound in FLV. Windows' export and media tools hand these to
  Media Foundation.
- Under Wayland, where the compositor draws no title bar (xdg-decoration;
  GNOME doesn't), the player draws a plain one of its own: the title, minimize,
  maximize and close, not themed, with no window menu or shadow
  (`TELECINE_CSD=1` asks for it everywhere). Without cursor-shape-v1 the
  pointer images come from the XCursor theme (`XCURSOR_THEME`, `XCURSOR_SIZE`).

**Not tested yet**

- macOS: nothing has run on a Mac yet. The code is built and linted for
  macOS, and the parts shared with the other systems are tested there.
  Window capture's client area and menus rest on ScreenCaptureKit's source
  rectangle, untried on a window.
- Linux: tested in containers, VA-API through a translated driver and NVDEC
  through a passed-through GPU. Recording, the player's full screen and drag
  and drop, and PipeWire's own latency have not run on a real desktop yet.
  The player's Wayland window ran on headless compositors, keys and the mouse
  through virtual devices; a file dragged over it got as far as the window
  accepting it, not to the drop. Its own title bar was only seen drawn, not
  clicked.
- Linux: VA-API's HEVC and AV1 encoders have run only on Mesa's d3d12
  driver under WSL (NVIDIA): encoding at a constant quantizer and CBR, 8 and
  10-bit, recording AV1 under Xvfb, and saving AVIF and HEIC. That driver
  fails an HEVC P frame that follows another for any program, so HEVC ran
  there only with a key frame every other frame. Intel's and AMD's drivers
  haven't run them.
- GPU decoding of MPEG-2 and VP8 through VA-API, of MPEG-2 through
  VideoToolbox and of VP8 through D3D11 hasn't run: no driver at hand
  decodes them. D3D11's MPEG-1 and MPEG-2 ran on an NVIDIA GPU.

**On Windows**

- D3D11 takes HEVC only as Main and Main 10, VP9 only as 8-bit 4:2:0 and AV1
  only as Main (8 and 10-bit 4:2:0); other HEVC, VP9 and AV1 go to the CPU.
  HEIC and AVIF go to the CPU when the GPU turns them down (small pictures,
  under 144 pixels a side on NVDEC).
- Export and the media tools read files with the crate's demuxer and
  decoders; Media Foundation only reads what the demuxer doesn't (ASF) or
  decodes what the crate has no decoder for. D3D11 decodes MPEG-1, MPEG-2
  and VP8 where the GPU has them (few have VP8). The crate's VP8 decoder
  runs on one thread, so 1080p VP8 on the CPU exports at about five times
  real time on 16 threads, against about seven with Media Foundation's
  decoder.

**On every system**

- The crate's own H.264 decoder shows 4:2:2 and 4:4:4 as 4:2:0.
- The crate's own HEVC decoder takes none of the screen content coding
  extensions (palette mode, intra block copy, adaptive colour transform) and
  no separate colour planes, and shows 4:2:2 and 4:4:4 as 4:2:0. Inter
  prediction above 12 bits, which no profile has, isn't exact. The CTBs of a
  picture of one slice and one tile without wavefronts decode one after
  another.
- The crate's own AV1 decoder takes profiles 0 to 2 (4:2:0, 4:2:2, 4:4:4
  and monochrome, 8 to 12 bits), shown as 4:2:0; large scale tile streams
  aren't read. Tiles decode on threads of their own and the filters run by
  rows beside them, so a stream of one tile uses few threads.
- Video codecs other than H.264, HEVC, VP8, VP9, AV1, MPEG-1, MPEG-2, ProRes
  and Motion JPEG (MPEG-4 Part 2, VC-1 and others) are not decoded; VP8 is
  decoded on the GPU by D3D11 and VA-API only, not by NVDEC or VideoToolbox.
  MPEG-1 and MPEG-2 are decoded 8-bit 4:2:0 and 4:2:2 (no scalable streams,
  no 4:4:4), on the GPU 4:2:0 only: MPEG-1 by D3D11, MPEG-2 by D3D11, VA-API
  and VideoToolbox (progressive sequences only there), not by NVDEC. A
  stream that turns 4:2:2 after its first pictures stops on the GPU. They
  are not encoded; `PacketRecorder` copies them.
- ProRes is decoded on the CPU, and on macOS with VideoToolbox first for
  progressive frames (interlaced ones go to the CPU, which deinterlaces
  them); VideoToolbox's decoding has been built but not run on a Mac. Either
  way it comes out as 10-bit 4:2:0: 4444's alpha channel is dropped, as
  decoded pictures have no alpha plane, and its 12 bits are cut to 10. It is
  not encoded; `PacketRecorder` copies it, alpha included, into MOV and
  Matroska only (not MP4, MPEG-TS, WebM or RTMP). Samples can be one level
  apart from other decoders', as RDD 36 leaves the exact IDCT open.
- Motion JPEG is decoded on the CPU only (no GPU's JPEG decoder is used):
  baseline and progressive Huffman-coded 8-bit frames, grey or YCbCr (not
  RGB or CMYK; no lossless, arithmetic-coded or 12-bit JPEG), shown as
  full-range 8-bit 4:2:0. Frames of two fields are woven in the field order
  MOV's `fiel` or Matroska's `FieldOrder` gives, bottom field first when
  the file doesn't say (AVI's `vprp` isn't read), then deinterlaced. It is
  not encoded; `PacketRecorder` copies it into MOV and Matroska only, format
  B frames made into plain JPEG.
- The VP9 encoder writes profile 0 only (8-bit 4:2:0): no 10-bit or 4:4:4
  (no recording or export pipeline hands it 10-bit pictures). Blocks go from
  64x64 down to 8x8 (no 4x4 or other sub-8x8 blocks), without compound
  prediction, segmentation or temporal filtering of the alternate reference.
  At realtime speed it predicts from the previous frame alone and uses
  square blocks; golden and hidden alternate reference frames, the 15-frame
  lookahead and rectangular blocks come at the slower speed. MPEG-TS doesn't
  carry VP9.
- The VP8 encoder uses no segmentation and no hidden alternate reference
  frames: the alternate reference holds the previous golden frame, at the
  slower speed only. VP8 in MP4 (`vp08`) and over RTMP (`vp08`, not in the
  Enhanced RTMP specification) plays in few players; WebM is its container.
- The crate's own VP9 decoder gives 4:2:0 pictures only: 4:4:4, 4:2:2 and
  4:4:0 streams come out with their chroma averaged down.
- Audio codecs other than AAC, MP3, MP2, Opus, Vorbis, FLAC, ALAC, AC-3,
  E-AC-3, DTS and PCM are not decoded: TrueHD, whose specification isn't
  public, and WMA, AC-4 and RealAudio among them. E-AC-3 enhanced
  coupling is rebuilt from its amplitudes only (its angle and chaos fields are
  reserved in the current standard); on the one public sample found, about a
  third of its frames still fail to parse and come out silent.
- DTS is decoded only when a stream uses neither ADPCM prediction nor high
  frequency vector coding: the standard doesn't publish the tables of either,
  and a frame that needs them fails as unsupported rather than sounding wrong.
  Disc and broadcast streams usually use them, so most real DTS doesn't
  decode yet. Of the rest only the core is decoded, up to 5.1 and 6.1 with
  the XCh channel; the DTS-HD extensions (96 kHz, XBR, XXCH, lossless and
  LBR) are left out, and so is dynamic range compression. DTS in MPEG-TS
  under stream type 0x06 is found only by its descriptor or registration. DTS
  isn't encoded.
- Copied packets go where the container carries them: MP4 and MOV take no
  Vorbis, and MP4 no 8-bit PCM; MPEG-TS takes no FLAC, ALAC or Vorbis, and
  PCM only as SMPTE 302M carries it, 16 or 24 bits at 48 kHz in 2, 4, 6 or
  8 channels; WebM takes AV1, VP8 or VP9 with Opus or Vorbis. Other pairs
  fail before anything is written. The configuration box MP4 and MOV need
  for AC-3, E-AC-3 and DTS from other containers is built from the first
  frame; for DTS-HD from the first asset of its extension substream.
  Big-endian PCM read from MOV comes out little endian, and 20-bit SMPTE
  302M as 24-bit samples.

## Features in detail

### Capture

Windows.Graphics.Capture records a monitor, a window (its client area or the
whole window), or a fixed area of either. Frames stay on the GPU from capture
to encoder.

On macOS, ScreenCaptureKit records a display, part of one or a window: its
client area (the window less the title bar) or the whole window, and with
secondary windows the window's app on its display cut to the window, so its
menus show. On Linux, X11 records a monitor, part of one or a window: the
application's own window or the window manager's frame around it, read with
the Composite extension so windows in front don't show; with secondary
windows, the pop-ups and dialogs of the same X client over it. Under Wayland the user
picks a monitor or window in the desktop's screen sharing dialog (the
xdg-desktop-portal ScreenCast interface) and the frames come over PipeWire;
a token from the first recording skips the dialog the next time.

### Video encoding

| Codec | NVIDIA | AMD and Intel | CPU |
|---|---|---|---|
| H.264 | NVENC | Media Foundation | x264 (`x264` feature) |
| HEVC | NVENC | Media Foundation | x265 (`x265` feature) |
| AV1 | NVENC | Media Foundation | SVT-AV1 (`svt-av1` feature) |
| VP8 | - | - | The crate's own, every system |
| VP9 | - | - | The crate's own, every system |

NVENC is used directly. Rate control: CBR, VBR, constant quality, constant QP
and lossless. On macOS, VideoToolbox encodes H.264 and HEVC. On Linux, VA-API
encodes H.264, HEVC (Main and Main 10) and AV1 (8 and 10-bit) with CBR, VBR
or constant QP, falling back to the CPU encoders when the GPU has no encoder
for the codec. Recording and export hand it 8-bit pictures.

VP9 is encoded on the CPU on every system by an encoder of the crate's own
(profile 0, 8-bit 4:2:0), picked with `Encoder::Hardware` and
`VideoCodec::Vp9`. Tile columns and superblock rows are coded on all cores:
on a 16-thread CPU the realtime speed (tuning preset 1 to 4) encodes 720p at
50 to 65 fps and 1080p at 32 to 39 fps. Presets 5 to 7 add golden and hidden
alternate reference frames from a 15-frame lookahead (sent as superframes),
rectangular blocks and a wider motion search: about 0.5 dB better at the same
bitrate, encoding 720p at 13 to 20 fps and 1080p at 8 to 13 fps. It goes into
WebM, Matroska and MP4 (`vp09`). Rate control: CBR, VBR, constant quality,
constant QP (0 to 255) and lossless (exact, with the Walsh-Hadamard transform).

VP8 has an encoder of the crate's own too, picked the same way with
`VideoCodec::Vp8`: key and inter frames from the last and golden frames,
16x16 and 4x4 intra modes, split motion vectors at quarter-pel, a loop filter
level searched per frame and up to eight token partitions, coded on all cores
in macroblock-row wavefronts. On a 16-thread CPU the realtime speed encodes
720p at about 90 fps and 1080p at about 60 fps; its pictures match libvpx's
realtime mode or better at the same bitrate. Rate control: CBR, VBR, constant
quality and constant QP (0 to 127).

### Audio

telecine records system sound, one process (such as a game) with the
processes it started, everything but one process, any playback device and
microphones. Each source can be its own track, mixed into one, or both. Each
has its own volume and mute that can change while recording, and a microphone
can have noise suppression. `audio_devices` lists the playback devices and
microphones. Tracks are encoded as AAC, HE-AAC, HE-AAC v2, Opus, MP3 or FLAC.

Windows uses WASAPI; macOS uses ScreenCaptureKit for system and process sound
(macOS 13), the microphone's audio unit, and a process tap for a playback
device (macOS 14.2); Linux uses PulseAudio or PipeWire's PulseAudio server,
with a program's streams followed as they come and go. Windows encodes AAC and
MP3 through Media Foundation; macOS uses AudioToolbox for AAC; elsewhere AAC-LC
and MP3 have encoders of this crate's own, and FLAC has one on every system.
Sound stays 32-bit float from capture through the mix, volume, mute and noise
suppression to the encoder on every system; AAC and MP3 through Media
Foundation get it as 16-bit PCM. FLAC tracks keep 24 bits by default;
`flac_bits(16)` makes smaller files, rounded without dither. HE-AAC (spectral band
replication over an AAC-LC core at half the rate, for 32 to 64 kbit/s stereo)
and HE-AAC v2 (parametric stereo over a mono core, 16 to 40 kbit/s) come from
the crate's own encoder on every system, at 32, 44.1 or 48 kHz. MP4, Matroska
and RTMP signal them in the decoder config; ADTS and MPEG-TS carry the AAC-LC
core, whose frames hold the rest, as players expect.

### Files, replay buffer and streaming

- Files are MP4, MOV, Matroska, WebM (AV1, VP8 or VP9 with Opus) or MPEG-TS (H.264 or
  HEVC with AAC, MP3 or Opus), fragmented by default so a crash still
  leaves a playable file.
- Recording can pause and resume, and start and stop files while the
  recording goes on. On Windows it can also show a picture in place of the
  capture.
- The replay buffer lives in memory or on disk; its last N seconds can be
  saved at any time.
- Live streaming goes out over RTMP and RTMPS, with reconnects and a choice of
  audio tracks. HEVC, AV1, VP8 and VP9 go out as Enhanced RTMP.

### Editing and export

For files you already have:

- Export: cut, crop, turn, scale, watermark, EBU R128 loudness, re-encode
  (sound as 32-bit float throughout, FLAC at 24 bits).
- Cuts copied without encoding that still start on the exact frame, in any
  video codec and the audio codecs the containers carry.
- Join, repair and probe.
- Thumbnails, contact sheets, animated GIFs or WebPs and audio waveforms.

Pictures with non-square pixels come out at their display aspect. Files are
read with the crate's own demuxers and decoders on every system, and sound
keeps its place against the first frame shown.

Export and the media tools decode video with `VideoDecoder` (below). On
Windows the pictures stay on the GPU: the video processor crops, turns and
scales them, HDR is tone mapped on shaders, the watermark drawn on shaders
and the GPU's encoder takes them without a copy; Media Foundation reads only
files the demuxer doesn't (ASF) or video the crate has no decoder for, and
NVDEC decodes when asked for. On macOS and Linux crop, turn, scale and
watermark run on the CPU, and the video is encoded with VideoToolbox on
macOS and with VA-API (H.264, HEVC, AV1) or the x264, x265 and SVT-AV1
features on Linux; VP8 and VP9 on the CPU on both.

### Video decoding

`VideoDecoder` has the same calls on every system and gives pictures in
display order with their colour information (BT.601, BT.709, BT.2020, PQ, HLG):

| System | Tried in turn | Pictures come as |
|---|---|---|
| Windows | D3D11 video decoding on your own device: H.264, HEVC and AV1 (10-bit included), VP8, VP9, MPEG-1, MPEG-2; then the CPU (H.264, HEVC, VP8, VP9, AV1, MPEG-1, MPEG-2, ProRes, Motion JPEG) | The GPU's as NV12 or P010 textures, nothing copied from the GPU; the CPU's as NV12 or P010 in memory, and as textures unless turned off |
| Linux | NVDEC (H.264, HEVC, VP9, AV1), VA-API (H.264, HEVC, VP8, VP9, MPEG-2), the CPU | NV12 or P010 in memory |
| macOS | VideoToolbox (H.264, HEVC, VP9 on macOS 11, AV1 where the Mac has it, progressive MPEG-2 and ProRes), the CPU | NV12 or P010 in memory |

On the CPU, H.264 is decoded by a decoder of this crate (Baseline, Extended
and Main to High 4:4:4 Predictive: 8 to 14 bits, 4:2:0, 4:2:2 and 4:4:4
shown as 4:2:0, lossless, field pictures and MBAFF frames, slice groups,
slices in any order, redundant pictures, data partitioning, SP and SI
slices; bit-exact on all 135 AVCv1 conformance streams and the FRExt and
professional ones it takes, about twice real time for 1080p60 on one core and faster
with more), and so are VP8
(bit-exact on the test vectors of RFC 6386, about 200 frames a second for
1080p on one core), HEVC (Main, Main 10, Main Still Picture and the range
extensions' profiles: 4:0:0, 4:2:2 and 4:4:4 brought to 4:2:0, up to 16
bits, every tool of version 1 and of the range extensions, tiles, wavefronts
and PCM included; bit-exact on all 147 conformance streams of version 1 and
all 49 of the range extensions, about 70 frames a second of 1080p on one
core and 340 on 16; wavefront rows, tiles and slices of a picture decode on
threads of their own, twice as fast or more for 1080p with tiles), VP9
(profiles 0 to 3, 10 and 12-bit included, 4:4:4, 4:2:2 and 4:4:0 brought
to 4:2:0; bit-exact on libvpx's test vectors; about 110 frames a second for 1080p on one core, over 300 on 16 with four
tile columns), and MPEG-1 and MPEG-2 video (Main and 4:2:2
profiles, frame and field pictures, every motion type; over 60 dB PSNR
against a reference decoder, 200 to 400 frames a second for 1080i on one
core), AV1 (profiles 0 to 2, 10 and 12-bit and monochrome included,
4:4:4 and 4:2:2 brought to 4:2:0, every tool of the Main profile with
superres, scaled references and film grain; bit-exact on libaom's test
vectors; 45 to 65 frames a second for 1080p on one core, about 80 on 16),
and ProRes (422 Proxy, LT, standard and HQ, 4444 and 4444 XQ, progressive
and interlaced; within one level of a reference decoder, about 50 frames a
second of 1080p 422 HQ on one core and 300 on eight), and Motion JPEG (in
AVI, MOV as `jpeg`, `mjpa` or `mjpb`, MP4 and Matroska; 4:2:0, 4:2:2 and
4:4:4 brought to 4:2:0, two-field frames, the annex K Huffman tables for
frames without their own; within one level of a reference decoder, about
150 frames a second of 1080p 4:2:2 on 16 threads). Interlaced H.264,
MPEG-2 and ProRes frames and Motion JPEG's field pairs come deinterlaced
(about a millisecond a 1080i frame on one core), the GPU's too: on Windows
by shaders that give the same samples, elsewhere on the CPU after a copy,
unless
`set_deinterlace(false)` asks for the woven fields, which `DecodedFrame` then
marks. None of these needs a decoder library of the system. On
Windows, CPU pictures are in memory (`DecodedFrame::luma` and `chroma`) and
copied to NV12 or P010 textures on your device too, so they draw like the
GPU's, unless `set_textures(false)` says otherwise. When a GPU decoder turns a stream down before its
first picture, the next one takes over from the start.
`VideoDecoder::with_decoder` picks the decoder on every system:
`Decoder::Auto` (the GPU's, then the CPU's), one GPU decoder alone
(`D3d11va` on Windows), whose refusals are errors, or `Decoder::Cpu`, whose
pictures on Windows then stay in memory only; `decoder()` says which one
decodes, the CPU once `Auto` has handed it the stream. On an 8-core,
16-thread desktop CPU, 10 s of 1080p60 at 7 Mb/s (noisy test pictures at a
game stream's bitrate) decode on the CPU at about 100 (H.264), 60 (HEVC) and
50 (VP9) frames a second on one thread and 800, 350 and 330 on all of them;
real time takes about 0.5 to 0.65 of a thread's time for H.264, 0.8 to 1.5
for HEVC and 0.65 to 1 for VP9: 3 to 9% of the CPU. Other builds ran beside,
so the rates on one thread are low. `FrameReader` turns any of these pictures
into scaled BGRA, HDR tone mapped to SDR, the CPU's straight from memory.

### Playback and decoding

| Type | What it does |
|---|---|
| `Demuxer` | Reads packets as they arrive (HLS, DASH, live), from any `Read`, or from a file or ranged reader with seeking |
| `VideoDecoder` | Decodes H.264, HEVC (10-bit and HDR10/HLG included), VP8, VP9, AV1, MPEG-1, MPEG-2, ProRes and Motion JPEG; see [Video decoding](#video-decoding) |
| `FrameReader` | Turns decoded frames into scaled BGRA for previews, tone mapping HDR to SDR |
| `AudioDecoder` | Turns AAC (LC, HE-AAC and HE-AAC v2 with parametric stereo), MP3 and MP2, Opus, Vorbis, FLAC, ALAC (Apple Lossless, from MP4, MOV and Matroska), AC-3 and E-AC-3 (up to 7.1, with spectral extension and the adaptive hybrid transform), the DTS core (up to 6.1, and only streams without prediction or vector coding; see [What's missing](#whats-missing)) and PCM into f32 PCM at the rate and channel count you ask for, with decoders of its own on every system. HE-AAC and parametric stereo match the ISO conformance references to the limit of their 24-bit samples |
| `save_audio` | Saves a track as WAV, FLAC, AAC or MP3; a track already in the target codec is copied. FLAC encoded from a lossy, float or deeper than 16-bit track is 24-bit, from 16-bit samples 16-bit |
| `subtitle_text`, `parse_subtitles` | Text subtitle tracks come out as packets that `subtitle_text` reads; `parse_subtitles` reads .srt and .vtt files |
| `SubtitleDecoder` | Turns PGS, VobSub and DVB subtitle packets into BGRA pictures placed on the video, with when they show and go |
| `PacketRecorder` | Writes the packets you read to MP4, MOV, MKV, WebM or MPEG-TS, a replay buffer and RTMP without decoding them |
| `Picture` | Opens, crops, turns, scales and saves pictures; formats under [Pictures](#pictures) |
| `Animation` | Opens, crops, turns, scales and saves animated GIF, WebP, APNG and JPEG XL, keeping each frame's time and the loop count |

### Containers

| Container | Read (`Demuxer`) | Written |
|---|---|---|
| MP4 | Yes | Yes |
| MOV | Yes | Yes |
| Matroska (MKV) | Yes | Yes |
| WebM | Yes | Yes: AV1, VP8 or VP9; Opus or Vorbis |
| MPEG-TS | Yes | Yes: H.264, HEVC, MPEG-1 or MPEG-2; AAC, MP3, MP2, Opus, AC-3, E-AC-3, DTS or PCM (SMPTE 302M) |
| MPEG-PS (`.mpg`, `.vob`) | Yes: MPEG-1 or MPEG-2 video; MPEG audio, AC-3, DTS, DVD LPCM; VobSub | No |
| MPEG video (`.m2v`, `.m1v`) | Yes | No |
| MP3 | Yes | Audio tracks (`save_audio`) |
| AAC | Yes | Audio tracks (`save_audio`) |
| WAV | Yes | Audio tracks (`save_audio`) |
| FLAC | Yes | Audio tracks (`save_audio`) |
| AC-3, E-AC-3 | Yes | No |
| DTS (16 or 14-bit words, DTS-HD files, in WAV) | Yes | No |
| Ogg | Yes: Opus, Vorbis, FLAC | No |
| AVI (OpenDML included) | Yes: H.264, HEVC, MPEG-1, MPEG-2, VP8, VP9, AV1, ProRes, Motion JPEG; PCM, MP3, MP2, AAC, AC-3, E-AC-3, DTS | No |
| FLV | Yes: H.264, AAC, MP3, PCM, and Enhanced RTMP's HEVC, AV1, VP9, VP8, Opus, FLAC, AC-3, E-AC-3 and multitrack | Over RTMP only, not as a file |

Text subtitle tracks are read from Matroska (SubRip, ASS, WebVTT) and from MP4
(timed text, WebVTT). Picture subtitles are read from Matroska (PGS, VobSub,
DVB), MPEG-TS (PGS, DVB) and MPEG-PS (VobSub); the player shows both kinds.

### Pictures

`Picture`, `Animation` and `telecine convert` handle these. Windows reads
through WIC and macOS through ImageIO; PNG, JPEG, WebP, GIF, JPEG XL, JPEG XR, BMP,
TIFF and ICO also have codecs of their own here, which Linux uses. The table is for
Windows.

Linux opens HEIC and AVIF through `VideoDecoder` (NVDEC, VA-API, or on the
CPU the crate's own HEVC and AV1 decoders): 8 and 10-bit 4:2:0, grids, transparency, turns,
mirrors and crops, nclx colours and ICC profiles, HDR tone mapped to SDR. It
saves AVIF and HEIC through the GPU's AV1 or HEVC encoder (VA-API), else
AVIF with SVT-AV1 (`svt-av1` feature), without it with an AV1 encoder of
the crate's own, and HEIC with an HEVC encoder of the crate's own. Camera raw
opens through the system's LibRaw, loaded at run time (`libraw23` or
`libraw20`), developed to sRGB with the camera's white
balance. macOS opens what ImageIO can't read of HEIC and AVIF the same way,
and where ImageIO has no encoder saves AVIF with SVT-AV1 or the crate's AV1
encoder and HEIC with the crate's HEVC encoder.

That HEVC encoder, written from the H.265 specification, codes one 8-bit
4:2:0 intra picture in the Main profile: coding units from 64x64 down to
4x4 blocks, the 35 intra modes, transform sizes and levels chosen by rate
and distortion, deblocking and SAO, one CTB row a thread. It is used on
the CPU even with the `x265` feature: at the same PSNR its files are 4 to
16% smaller than x265's (medium preset, tuned for PSNR), and a 12 MP
picture takes about as long, 2.3 seconds at quality 90 on 16 threads.
Windows uses it where the GPU has no HEVC encoder.

| Format | Opened | Saved |
|---|---|---|
| JPEG | Yes | Yes, quality 1 to 100 (90 by default), full colour detail from 90 up; transparency laid over white |
| PNG | Yes, APNG animations included | Yes, with transparency; animations as APNG |
| WebP | Yes, with a decoder of its own: lossy, lossless, transparency, animation | Yes, with an encoder of its own: lossy (VP8) with transparency, lossless (VP8L) at quality 100, still or animated |
| HEIC, HEIF | Yes, through the Store extensions; without them on the GPU, or on the CPU with a decoder of its own (HEVC 8-bit 4:2:0, grids and transparency included) | Yes, through the GPU's HEVC encoder, else with an encoder of its own on the CPU, with transparency, up to 8192 pixels a side |
| AVIF | Yes, through the Store extensions; without them on the GPU, or on the CPU with a decoder of its own (8 and 10-bit, grids and transparency included) | Yes, through the GPU's AV1 encoder or SVT-AV1 (`svt-av1` feature) up to 8192 pixels a side, else with an encoder of its own (8-bit 4:2:0) up to 16384; with transparency |
| GIF | Yes, with a decoder of its own, animation included | Yes, one frame or an animation in up to 255 colours, exact when it has no more (videos become animated GIFs or WebPs through `telecine gif`) |
| BMP | Yes | Yes; transparency laid over white |
| TIFF | Yes | Yes, with transparency |
| JPEG XR | Yes, with a decoder of its own on every system: grey and RGB at every bit depth (8 and 16-bit, half and full float, fixed point, RGBE, packed), tiles, transparency; HDR tone mapped to SDR like HDR video | Yes, with an encoder of its own: 8-bit, lossy (4:4:4 from quality 50, 4:2:0 below) with transparency, lossless at quality 100 |
| ICO, camera raw | Yes | No |
| JPEG XL | Yes, with a decoder of its own: lossy, lossless, transparency, animation | Yes, with an encoder of its own: lossy (VarDCT), lossless (Modular) at quality 100, still or animated |

Pictures are turned by their Exif orientation and converted to sRGB when
opened; they can be cropped, turned and scaled before saving. `Animation`
opens GIF, WebP, APNG and JPEG XL with every frame, and `telecine convert`
turns any of these animations into another, with the same timing and loop
count.

## Requirements

- Windows 10 1903 or later; Windows 11 24H2 for the lowest capture overhead.
  Process audio capture needs Windows 10 2004.
- A GPU with a video encoder for hardware encoding. AV1 needs an NVIDIA RTX 40,
  AMD RX 7000 or Intel Arc or newer.
- Rust 1.88 or later and the MSVC toolchain.
- macOS 12.3 or later for recording on macOS.
- X11, or Wayland with xdg-desktop-portal and PipeWire, and PulseAudio or
  PipeWire's PulseAudio server for sound, for recording on Linux.
- For video decoding on Linux, any of: the NVIDIA driver (libcuda,
  libnvcuvid) or a VA-API driver (libva with iHD, i965 or Mesa). The CPU
  decodes H.264, HEVC, VP8, VP9, AV1, MPEG-2, ProRes and Motion JPEG without any of them.
  HEIC and AVIF pictures use the same decoders.
- For camera raw pictures on Linux: LibRaw (the libraw23 or libraw20 package).
- For `telecine play` on Linux: a Wayland compositor with xdg-shell (used
  when `WAYLAND_DISPLAY` is set, X11 otherwise or when that fails) or an X
  server, and PulseAudio or PipeWire's PulseAudio server; libxkbcommon for the
  keyboard layout under Wayland (keys follow a US layout without it);
  fontconfig and FreeType for subtitles, which fall back to a built-in font
  without them.

## Usage

```text
cargo add telecine
```

```rust,no_run
use std::time::Duration;
use telecine::{Recorder, VideoCodec};

fn main() -> telecine::Result<()> {
    let recorder = Recorder::builder("game.mp4")
        .codec(VideoCodec::Hevc)
        .fps(60)
        .bitrate_kbps(20_000)
        .start()?;
    std::thread::sleep(Duration::from_secs(10));
    let stats = recorder.stop()?;
    println!("{} frames, {} bytes", stats.frames_encoded, stats.bytes);
    Ok(())
}
```

A replay buffer of the last two minutes, saved on demand:

```rust,no_run
use telecine::RecorderBuilder;

fn main() -> telecine::Result<()> {
    let recorder = RecorderBuilder::replay_only(120).start()?;
    // ... when something worth keeping happens:
    recorder.save_replay("clip.mp4", Some(30))?;
    Ok(())
}
```

Exporting part of a file at 720p:

```rust,no_run
use std::time::Duration;
use telecine::Export;

fn main() -> telecine::Result<()> {
    let stats = Export::new("game.mp4", "clip.mp4")
        .range(Duration::from_secs(5)..Duration::from_secs(20))
        .max_height(720)
        .run(|done| {
            println!("{:.0}%", done * 100.0);
            true
        })?;
    println!("{} frames at {:.1}x real time", stats.frames, stats.speed);
    Ok(())
}
```

[`examples/record.rs`](examples/record.rs) records with most of the options
from the command line:

```text
cargo run --release --example record -- 10 hevc 60 20000 out.mp4 --window game --tracks app,mic
```

## Command line

[`telecine-cli`](crates/telecine-cli) builds a `telecine` program on the
library, to probe, convert, join, repair, record and play files.
[Releases](https://github.com/xacnio/telecine/releases) have it built for
Windows, Linux and macOS (x86_64 and Arm), also with x264 and x265 (`-gpl`,
x86_64 only, under the GPL); `cargo binstall telecine-cli` fetches those, and
`cargo install telecine-cli` builds it:

```text
cargo install telecine-cli

telecine probe live.ts                      # tracks, length, frame rate, bitrate
telecine probe clip.mp4 --packets --json    # every packet, as JSON
telecine convert live.ts clip.mp4 --copy -s 1:30 -e 2:00
telecine convert clip.mp4 small.mkv --codec hevc --height 720 --bitrate 4000 --audio opus
telecine convert talk.mp4 small.mp4 --bitrate 800 --audio he-aac-v2 --audio-bitrate 32
telecine convert clip.mp4 short.mp4 --crop 1080:1080:420:0 --watermark logo.png --loudness -14
telecine convert film.mkv sound.flac --audio-track 2   # or .wav, .aac or .mp3; the same codec is copied
telecine convert clip.mp4 rtmp://live.example.com/app/key   # streams it in real time
telecine join part1.mp4 part2.mp4 -o whole.mp4
telecine thumbnail clip.mp4 cover.jpg -t 1:05     # or --sheet 4x4 for a contact sheet
telecine convert photo.heic photo.jpg --quality 85 --height 1080
telecine gif clip.mp4 moment.gif -s 12 -e 16 --width 480 --fps 15   # or moment.webp
telecine convert moment.gif moment.webp     # animated; --quality 100 is lossless
telecine repair cut-off.mp4
telecine record game.mp4 --window "Game" --tracks app,mic --denoise -t 60
telecine audio-devices                      # ids for --tracks mic:ID and out:ID
telecine play clip.mp4                      # keys below; drop another file on the window to play it
telecine play film.mkv --audio-track 2 --speed 1.5 --loop
telecine play film.mp4 --sub film.tr.srt    # film.srt or film.vtt beside it is found by itself
telecine play https://example.com/live/master.m3u8 --hls-height 720
telecine probe https://example.com/live/master.m3u8 -t 30
```

`--help` after any command lists its options. Where a file goes in, so can
an HLS playlist's address: live streams start at the live edge, Amazon IVS
low-latency HLS included.

Probing, copying, joining, repairing and converting pictures and animations
work everywhere, and so do encoding video again, `thumbnail` and `gif`.
`play` opens a window on every system, and recording works where the library records.
`--features x264,x265` builds the CPU encoders in, which puts the program
under the GPL (see [License](#license)).

### Player keys

| Key | Action |
|---|---|
| Space | Pause |
| Left, Right | Seek 5 s |
| Page Up, Page Down | Seek 60 s |
| 0 to 9 | Jump to that tenth |
| `.`, `,` | Step a picture on or back |
| `[` and `]` (or `-` and `+`) | Change the speed |
| Backspace | Set the speed back |
| A | Switch the sound track |
| S | Switch the subtitles |
| L | Loop |
| Up, Down, mouse wheel | Volume |
| M | Mute |
| F, double click | Full screen |
| Esc, Q | Quit |

## Cargo features

| Feature | Default | What it adds | Building it needs |
|---|---|---|---|
| `opus` | yes | Opus audio | CMake |
| `rtmps` | yes | `rtmps://` streaming over the system's TLS: SChannel, Secure Transport or OpenSSL | |
| `hls` | yes | HLS input with `Hls`, Amazon IVS low-latency HLS included | |
| `x264` | no | Software H.264 (GPL, see below) | nasm on `PATH` for speed |
| `x265` | no | Software HEVC (GPL, see below) | CMake, a C++ compiler, nasm for speed |
| `svt-av1` | no | Software AV1; x86_64, and aarch64 on macOS and Linux | CMake, nasm for speed on x86_64 |

The encoder sources come as git submodules; clone with
`git clone --recursive`, or run `git submodule update --init` after cloning.

## License

telecine's own code is licensed under either of the [MIT license](LICENSE-MIT) or the
[Apache License, Version 2.0](LICENSE-APACHE), at your option.

The `x264` and `x265` features bring in x264 and x265 through their own
crates, [`telecine-x264-sys`](crates/telecine-x264-sys) and
[`telecine-x265-sys`](crates/telecine-x265-sys), which are licensed under the
GNU General Public License, version 2 or later, like the encoders. A program
built with either feature has to be distributed under the GPL. Without them
nothing of the GPL is built in.

Unless you explicitly state otherwise, any contribution you submit for
inclusion in telecine is dual licensed as above, without any additional terms
or conditions.

It builds in third-party code under these licenses:

| Code | Where | License |
|---|---|---|
| x264 | `crates/telecine-x264-sys/vendor/x264` | GPL-2.0-or-later |
| x265 | `crates/telecine-x265-sys/vendor/x265` | GPL-2.0-or-later |
| SVT-AV1 | `vendor/svt-av1` | BSD-3-Clause-Clear, with the Alliance for Open Media patent license |
| Opus | `vendor/opus` | BSD-3-Clause |
| NVIDIA Video Codec SDK headers | `vendor/nvenc`, `vendor/nvdec` | MIT |
| PacketVideo AAC decoder (tables) | `src/aac` | Apache-2.0 |
| libxaac (SBR details) | `src/aac/sbr` | Apache-2.0 |
| Apple ALAC (Golomb decoding, predictor) | `src/alac.rs` | Apache-2.0 |
| libjxl (tables and steps) | `src/jxl` | BSD-3-Clause |
| jxl-oxide (transforms, ICC) | `src/jxl` | MIT or Apache-2.0 |
| VP8 data format, RFC 6386 (tables and steps) | `src/webp/vp8` | BSD-3-Clause |
| Chromium (VA-API's VP8 buffer conventions) | `src/linux/va/params.rs` | BSD-3-Clause |
| The Independent JPEG Group's software (IDCT, FDCT, upsampling) | `src/jpeg` | IJG license |

[NOTICE](NOTICE) holds their copyright notices and license texts. This
software is based in part on the work of the Independent JPEG Group.

The codecs written here (AAC and MP3 decoders and encoders, FLAC, Vorbis, AC-3 and E-AC-3, DTS, H.264, VP8 video and WebP, MPEG-1 and MPEG-2 video, ProRes, VP8L WebP, JPEG XL, JPEG,
PNG and deflate, GIF, TIFF, BMP, HEIF, PGS, VobSub and DVB subtitles) name the specifications and code they
follow in their source files.

Noise suppression uses the `nnnoiseless` crate, a Rust port of RNNoise with
its trained model, under the BSD-3-Clause license.

NVENC and NVDEC are loaded from the NVIDIA driver at run time, and on Linux
libva and LibRaw from the system; nothing of them is
distributed. Shipping software that encodes or decodes H.264, HEVC or
AAC can need patent licenses in some countries; that is up to whoever
distributes it.
