# telecine

> [!WARNING]
> telecine is still in development. Its API can change between versions, and
> parts of it, macOS above all, have not run on real hardware yet. See
> [What's missing](#whats-missing).

Screen, window and audio recording with GPU encoding, muxing, replay buffers,
RTMP streaming and export, in one Rust crate, on Windows, macOS and Linux.
[What's missing](#whats-missing) lists every gap.

- **Recording**: a monitor, a window or part of either, kept on the GPU from capture to encoder.
- **Encoding**: H.264, HEVC and AV1 on NVIDIA, AMD and Intel GPUs or on the CPU; VP8 and VP9 with encoders of its own.
- **Audio**: system sound, one app, microphones, each as its own track or mixed. AAC (HE-AAC v2
  included), MP3, Opus, Vorbis, FLAC, ALAC, AC-3, E-AC-3 and some DTS decoded, and AAC, MP3 and
  FLAC encoded, with code of its own on every system.
- **Files**: MP4, MOV, Matroska, WebM and MPEG-TS that stay playable after a crash.
- **Replay buffer**: keep the last N seconds and save them at any time.
- **Live streaming**: RTMP and RTMPS, with reconnects.
- **Editing and export**: cut, crop, scale, watermark, join, split, tags, repair, thumbnails, GIFs.
- **Video decoding**: on the GPU (D3D11, NVDEC, VA-API, VideoToolbox) and on the CPU with decoders
  of its own: H.264, HEVC, VP8, VP9, AV1, MPEG-1, MPEG-2, ProRes and Motion JPEG.
- **Pictures**: open and save JPEG, PNG, WebP, JPEG XL, HEIC, AVIF, TIFF and more, with codecs of its own
  for most; animated GIF, WebP, APNG and JPEG XL, and converting between them.
- **Playback**: read, decode and play files and live streams (HLS, DASH).
- **Command line**: a `telecine` program to probe, convert, record and play files.

## Platform support

| | Windows | macOS | Linux |
|---|---|---|---|
| Status | Complete, tested on real hardware | Built and checked, not run on a Mac yet | Tested in containers, recording not run on a real desktop yet |
| System | Windows 10 1903 or later | macOS 12.3 or later | X11, or Wayland through the desktop portal |
| Capture | Monitor, window (client area or whole, with its pop-ups or without), fixed area of either | Display, part of one, window (client area or whole, with its menus or without) | Monitor, part of one, window (client area or whole, with its pop-ups or without); under Wayland the one picked in the screen sharing dialog |
| Video encoding | NVENC, Media Foundation (AMD, Intel); CPU: x264, x265, SVT-AV1, VP8, VP9 | VideoToolbox: H.264, HEVC; CPU: SVT-AV1, VP8, VP9 | VA-API: H.264, HEVC, AV1; CPU: x264, x265, SVT-AV1, VP8, VP9 |
| Audio capture | System, one process, all but one process, any playback device, microphones | The same; system sound and processes need macOS 13, a playback device macOS 14.2 | The same, from PulseAudio or PipeWire |
| Audio tracks, live controls | A track per source, mixed or both; volume, mute, noise suppression, delay; pause, move the area, cover picture, freeze, restart, snapshots | The same | The same |
| Audio codecs | AAC, HE-AAC, HE-AAC v2, Opus, MP3, FLAC | The same | The same |
| Files, replay buffer, streaming, export, media tools | Yes | Yes | Yes |
| Video decoding | D3D11, the CPU | VideoToolbox, the CPU | NVDEC, VA-API, the CPU |
| Pictures | WIC, and codecs of its own | ImageIO, and codecs of its own | Codecs of its own; camera raw through LibRaw |
| Player (`telecine play`) | D3D11, WASAPI | AppKit, AudioUnit | Wayland or X11, PulseAudio |

The CPU encoders x264, x265 and SVT-AV1 come with the `x264`, `x265` and
`svt-av1` features; Linux uses them where VA-API has no encoder for the
codec. Opus needs the `opus` feature (on by default); AAC, MP3 and FLAC need
none.

## What's missing

**Not run on real hardware yet**

- macOS: nothing has run on a Mac. The code is built and linted for macOS,
  and the parts shared with the other systems are tested elsewhere.
- Linux: tested in containers, VA-API through a translated driver and NVDEC
  through a passed-through GPU. Recording, the player's full screen and drag
  and drop, and PipeWire's latency haven't run on a real desktop; the
  player's Wayland window ran on headless compositors only.
- VA-API's HEVC and AV1 encoders ran only on Mesa's d3d12 driver under WSL,
  which fails an HEVC P frame that follows another, so HEVC ran there with
  every other frame a key frame. Intel's and AMD's drivers haven't run them.
- GPU decoding of MPEG-2 and VP8 through VA-API, of MPEG-2 and ProRes through
  VideoToolbox and of VP8 through D3D11 hasn't run. D3D11's MPEG-1 and
  MPEG-2 ran on an NVIDIA GPU.

**macOS and Linux, compared with Windows**

- `gpu_priority` raises the recording threads' CPU priority, as there is no
  public way to raise a process's GPU priority (on Linux only with
  `CAP_SYS_NICE` or a high enough `RLIMIT_NICE`).
- macOS finds a window's client area by cutting the standard title bar
  height off its top, so an app that draws into its title bar loses that
  strip. Under Wayland a window comes as the desktop draws it, and the client
  area and secondary windows settings don't apply.
- macOS encodes only H.264 and HEVC on the GPU; AV1 needs `svt-av1`.
- Camera raw on Linux needs LibRaw installed.
- Under Wayland without a compositor title bar (GNOME), the player draws a
  plain one: title, minimize, maximize and close, no window menu or shadow
  (`TELECINE_CSD=1` asks for it everywhere). Without cursor-shape-v1 the
  pointer comes from the XCursor theme.

**Windows**

- D3D11 decodes HEVC only as Main and Main 10, VP9 only as 8-bit 4:2:0 and AV1
  only as Main; the rest goes to the CPU, as do HEIC and AVIF the GPU turns
  down (under 144 pixels a side on NVDEC).
- Media Foundation still reads ASF and the codecs the crate doesn't decode
  (below) for export and the media tools.

**Codecs, on every system**

- Not read: ASF files (WMV, WMA), whose specification may not be used for
  open-source code; MPEG-4 Part 2, VC-1, WMV, H.263 and VP6 video; TrueHD
  (no public specification), WMA, AC-4, RealAudio, Speex and Nellymoser
  sound.
- Decoded pictures are 4:2:0 (NV12 or P010): 4:2:2, 4:4:4 and 4:4:0 streams
  come out with their chroma averaged down, ProRes 4444 without its alpha and
  at 10 bits, Motion JPEG as full-range 8-bit.
- HEVC: inter prediction above 12 bits, which no profile has, isn't exact.
  A picture of one slice and one tile without wavefronts decodes its CTBs one
  after another, with the loop filters on a second thread.
- AV1: profiles 0 to 2, no large scale tile streams; a stream of one tile
  uses few threads.
- MPEG-1 and MPEG-2: no scalable streams or 4:4:4. On the GPU 4:2:0 only
  (MPEG-1 on D3D11; MPEG-2 on D3D11, VA-API and VideoToolbox, progressive
  only there; not NVDEC), and a stream that turns 4:2:2 after its first
  pictures stops there. VP8 decodes on the GPU with D3D11 and VA-API only.
- ProRes samples can be one level apart from other decoders', as RDD 36
  leaves the IDCT open.
- Motion JPEG: on the CPU only; baseline and progressive 8-bit, grey or
  YCbCr (no RGB, CMYK, lossless, arithmetic-coded or 12-bit JPEG). Frames of
  two fields are woven in the order MOV's `fiel` or Matroska's `FieldOrder`
  gives, else bottom field first (AVI's `vprp` isn't read).
- MPEG-1, MPEG-2, ProRes and Motion JPEG aren't encoded; `PacketRecorder`
  copies them, ProRes and Motion JPEG into MOV and Matroska only.
- The VP9 encoder writes profile 0 (8-bit 4:2:0) only, with blocks from 64x64
  down to 8x8 and no compound prediction, segmentation or temporal filtering.
  Its realtime speed predicts from the previous frame alone. MPEG-TS doesn't
  carry VP9.
- The VP8 encoder uses no segmentation and no hidden alternate reference.
  VP8 in MP4 or over RTMP plays in few players; WebM is its container.
- AVIF and HEIC saved with the crate's own encoders are 8-bit 4:2:0, as the
  picture pipeline is 8-bit; the AV1 one has no loop restoration.
- E-AC-3 enhanced coupling is rebuilt from its amplitudes only (its angle
  and chaos fields are reserved in the standard); on the one public sample
  found, about a third of the frames still come out silent.
- DTS: streams with ADPCM prediction or high frequency vector coding, whose
  tables the standard doesn't publish, fail as unsupported. Disc and
  broadcast streams usually use them, so most real DTS doesn't decode yet.
  Only the core is decoded (up to 6.1 with XCh): no DTS-HD extensions, no
  dynamic range compression, no encoding. DTS in MPEG-TS under stream type
  0x06 is found only by its descriptor or registration.
- Copied packets go only where the container carries them: MP4 and MOV take
  no Vorbis, MP4 no 8-bit PCM; MPEG-TS takes no FLAC, ALAC or Vorbis, and PCM
  only as SMPTE 302M (16 or 24 bits, 48 kHz, 2 to 8 channels); WebM takes AV1,
  VP8 or VP9 with Opus or Vorbis. Other pairs fail before anything is
  written. Big-endian PCM from MOV comes out little endian, 20-bit SMPTE 302M
  as 24-bit.
- A copied join fills a file's missing sound with silence only for AAC,
  MP3 and Opus; with other codecs the sound after it plays early by that
  much. Join and split drop subtitles and chapters. MPEG-TS and HLS carry no subtitles,
  HLS no chapters; MP4 chapters are written only as a `chpl` list, and
  WebVTT cue settings are dropped.

## Features in detail

### Capture

Windows.Graphics.Capture records a monitor, a window (its client area or the
whole window), or a fixed area of either. Frames stay on the GPU from capture
to encoder.

On macOS, ScreenCaptureKit records a display, part of one or a window (its
client area or the whole window; with secondary windows, its app cut to the
window, so its menus show). On Linux, X11 records a monitor, part of one or a
window through the Composite extension, so windows in front don't show; with
secondary windows, the pop-ups and dialogs of the same client too. Under
Wayland the user picks a monitor or window in the desktop's screen sharing
dialog and the frames come over PipeWire; a token from the first recording
skips the dialog the next time.

### Video encoding

| Codec | NVIDIA | AMD and Intel | macOS | Linux GPU | CPU |
|---|---|---|---|---|---|
| H.264 | NVENC | Media Foundation | VideoToolbox | VA-API | x264 (`x264` feature) |
| HEVC | NVENC | Media Foundation | VideoToolbox | VA-API | x265 (`x265` feature) |
| AV1 | NVENC | Media Foundation | - | VA-API | SVT-AV1 (`svt-av1` feature) |
| VP8, VP9 | - | - | - | - | The crate's own |

Rate control: CBR, VBR, constant quality, constant QP and lossless on NVENC;
CBR, VBR or constant QP on VA-API (HEVC Main and Main 10, AV1 8 and 10-bit;
recording and export hand it 8-bit pictures).

The crate's VP9 and VP8 encoders are picked with `Encoder::Hardware` and
`VideoCodec::Vp9` or `Vp8`. The VP9 encoder (profile 0) codes tile columns and
superblock rows on all cores: on a 16-thread CPU its realtime presets (1 to 4)
encode 1080p at 32 to 39 fps; presets 5 to 7 add golden and hidden alternate
reference frames from a 15-frame lookahead, rectangular blocks and a wider
search, about 0.5 dB better at 8 to 13 fps. Its VP8 encoder codes
macroblock-row wavefronts with up to eight token partitions, 1080p at about 60
fps, matching libvpx's realtime mode or better. Both take CBR, VBR, constant
quality and constant QP, VP9 lossless too, and go into WebM, Matroska and MP4.

### Audio

telecine records system sound, one process (such as a game) with the
processes it started, everything but one process, any playback device and
microphones, each as its own track, mixed into one, or both. Each has its own
volume and mute that can change while recording; a microphone can have noise
suppression. `audio_devices` lists the devices.

Windows uses WASAPI; macOS ScreenCaptureKit (macOS 13), the microphone's audio
unit and a process tap for a playback device (macOS 14.2); Linux PulseAudio or
PipeWire's PulseAudio server. Sound stays 32-bit float up to the encoder.
Windows encodes AAC and MP3 through Media Foundation (from 16-bit PCM), macOS
AAC through AudioToolbox; elsewhere AAC-LC and MP3 have encoders of the
crate's own, and so do FLAC (24-bit by default, `flac_bits(16)` for smaller
files), HE-AAC (32 to 64 kbit/s stereo) and HE-AAC v2 (16 to 40 kbit/s) on
every system.

### Files, replay buffer and streaming

- Files are MP4, MOV, Matroska, WebM or MPEG-TS, fragmented by default so a
  crash still leaves a playable file.
- Recording can pause and resume, and start and stop files while it goes on.
- The replay buffer lives in memory or on disk; its last N seconds can be
  saved at any time.
- Live streaming goes out over RTMP and RTMPS, with reconnects and a choice of
  audio tracks. HEVC, AV1, VP8 and VP9 go out as Enhanced RTMP.

### Editing and export

- Export: cut, crop (also to the content inside black bars), turn, flip,
  scale, fit to a size with bars or by cropping, brightness, contrast,
  saturation, gamma, grey, watermark, frame rate, speed (the sound keeps its
  pitch), fades, reverse, loops, keyframe interval, re-encode. On Windows the
  colours are changed on the GPU, elsewhere on the CPU, with the same result.
  Reverse decodes in pieces from keyframes, so long ranges take longer but
  no more memory.
- Sound in an export: EBU R128 loudness or peak normalization, volume with a limiter, mono or
  stereo downmix, resampling, any set of tracks, all tracks mixed into one,
  or another file's sound added or put in its place at an offset. Video or
  sound can be dropped, also when copying. Silence at the start and end can
  be cut, picture and sound together.
- Detection of silences, black stretches and scene changes, within about a
  millisecond of common tools; `split` can cut at them.
- Cuts copied without encoding that still start on the exact frame.
- Join files: copied when their tracks match, with times running on from one
  file to the next and sound in sync at every seam; otherwise encoded again into one size, with black bars
  and silence where a file has no sound.
- Split at keyframes without encoding, every N seconds, at given times, by
  size, or at scene changes or silences.
- File tags (title and the rest) are kept, changed or stripped in MP4, MOV,
  Matroska and WebM; MP4 and MOV files put their index first, ready for the
  web.
- Subtitle tracks: kept when copying or converting, added from SRT, WebVTT
  or ASS files with a language and default or forced flags, and saved back
  out as files. Matroska takes every kind, picture subtitles included; MP4
  and MOV take text as timed text; WebM takes WebVTT.
- Chapters are kept, cut to the range and moved with speed, reverse and
  loops, or set from a text file, in MP4, MOV, Matroska and WebM. MPEG-TS
  gets the title as its service name.
- HLS output: a playlist with MPEG-TS or fragmented MP4 segments cut at
  keyframes, by copy or encoding.
- Repair and probe.
- Thumbnails, contact sheets, animated GIFs or WebPs and audio waveforms.
- Frames saved as numbered pictures, all of them or one every N seconds.
- Videos from pictures: a cover over a song, lasting as long as the sound,
  or a slideshow of pictures of any size, fitted with black bars.
- Cover art read, written and kept in MP4, MOV, Matroska, MP3 and FLAC.

Files are read with the crate's own demuxers and decoders, pictures with
non-square pixels come out at their display aspect, and sound keeps its place
against the first frame shown. On Windows the pictures stay on the GPU: the
video processor crops, turns and scales them, shaders tone map HDR and draw
the watermark, and the GPU's encoder takes them without a copy. On macOS and
Linux crop, turn, scale and watermark run on the CPU.

### Video decoding

`VideoDecoder` has the same calls on every system and gives pictures in
display order with their colour information (BT.601, BT.709, BT.2020, PQ, HLG):

| System | Tried in turn | Pictures come as |
|---|---|---|
| Windows | D3D11 (H.264, HEVC, AV1, VP8, VP9, MPEG-1, MPEG-2), then the CPU | The GPU's as NV12 or P010 textures; the CPU's in memory, and as textures unless turned off |
| Linux | NVDEC (H.264, HEVC, VP9, AV1), VA-API (H.264, HEVC, VP8, VP9, MPEG-2), the CPU | NV12 or P010 in memory |
| macOS | VideoToolbox (H.264, HEVC, VP9, AV1 where the Mac has it, progressive MPEG-2 and ProRes), the CPU | NV12 or P010 in memory |

The CPU decoders are the crate's own, so no decoder library of the system is
needed:

| Codec | What it takes | Checked against | 1080p frames a second |
|---|---|---|---|
| H.264 | Baseline, Extended, Main to High 4:4:4 Predictive, 8 to 14 bits, lossless, field pictures and MBAFF, slice groups, SP and SI slices, data partitioning | Bit-exact on all 135 AVCv1 conformance streams and the FRExt ones it takes | About 100 on one thread, 800 on 16 |
| HEVC | Main, Main 10, Main Still Picture, the range extensions (4:0:0 to 4:4:4, up to 16 bits, separate colour planes) and screen content coding (palette, intra block copy, adaptive colour transform; GPUs refuse it), tiles, wavefronts, PCM | Bit-exact on all 147 version 1, 49 range extensions and 15 screen content conformance streams | About 70 on one thread, 340 on 16 |
| VP8 | Everything | Bit-exact on RFC 6386's test vectors | About 180 on one thread, 400 to 870 on 16 (more with more token partitions) |
| VP9 | Profiles 0 to 3, 8 to 12 bits | Bit-exact on libvpx's test vectors | About 110 on one thread, 300 on 16 with four tile columns |
| AV1 | Profiles 0 to 2, 8 to 12 bits and monochrome, superres, scaled references, film grain | Bit-exact on libaom's test vectors | 45 to 65 on one thread, about 80 on 16 |
| MPEG-1, MPEG-2 | Main and 4:2:2 profiles, frame and field pictures | Over 60 dB PSNR against a reference decoder | 200 to 400 (1080i) on one thread |
| ProRes | 422 Proxy, LT, standard and HQ, 4444 and 4444 XQ, progressive and interlaced | Within one level of a reference decoder | About 50 (422 HQ) on one thread, 300 on 8 |
| Motion JPEG | In AVI, MOV (`jpeg`, `mjpa`, `mjpb`), MP4 and Matroska; 4:2:0, 4:2:2, 4:4:4, two-field frames | Within one level of a reference decoder | About 150 (4:2:2) on 16 threads |

Playing 1080p60 at a game stream's bitrate takes 3 to 9% of an 8-core,
16-thread CPU with H.264, HEVC or VP9.

Interlaced H.264, MPEG-2, ProRes and Motion JPEG come deinterlaced (about a
millisecond a 1080i frame on one core; on Windows the GPU's pictures by
shaders giving the same samples), unless `set_deinterlace(false)` asks for
the woven fields. `VideoDecoder::with_decoder` picks the decoder:
`Decoder::Auto` (the GPU's, then the CPU's, which takes over from the start
when the GPU turns a stream down), one GPU decoder alone, whose refusals are
errors, or `Decoder::Cpu`; `decoder()` says which one decodes. On Windows CPU
pictures are in memory (`DecodedFrame::luma` and `chroma`) and also copied to
textures unless `set_textures(false)`. `FrameReader` turns any of these
pictures into scaled BGRA, HDR tone mapped to SDR.

### Playback and decoding

| Type | What it does |
|---|---|
| `Demuxer` | Reads packets as they arrive (HLS, DASH, live), from any `Read`, or from a file or ranged reader with seeking |
| `VideoDecoder` | Decodes video; see [Video decoding](#video-decoding) |
| `FrameReader` | Turns decoded frames into scaled BGRA for previews, tone mapping HDR to SDR |
| `AudioDecoder` | Turns AAC (LC, HE-AAC, HE-AAC v2), MP3, MP2, Opus, Vorbis, FLAC, ALAC, AC-3 and E-AC-3 (up to 7.1), the DTS core and PCM into f32 PCM at the rate and channel count you ask for. HE-AAC matches the ISO conformance references |
| `save_audio` | Saves a track as WAV, FLAC, AAC or MP3; a track already in the target codec is copied |
| `subtitle_text`, `parse_subtitles` | Text subtitle tracks come out as packets that `subtitle_text` reads; `parse_subtitles` reads .srt and .vtt files |
| `SubtitleDecoder` | Turns PGS, VobSub and DVB subtitle packets into BGRA pictures placed on the video, with when they show and go |
| `PacketRecorder` | Writes the packets you read to MP4, MOV, MKV, WebM or MPEG-TS, a replay buffer and RTMP without decoding them |
| `Picture` | Opens, crops, turns, scales and saves pictures; formats under [Pictures](#pictures) |
| `Animation` | Opens, crops, turns, scales and saves animated GIF, WebP, APNG and JPEG XL, keeping each frame's time and the loop count |

### Containers

| Container | Read (`Demuxer`) | Written |
|---|---|---|
| MP4, MOV, Matroska (MKV) | Yes | Yes |
| WebM | Yes | Yes: AV1, VP8 or VP9; Opus or Vorbis |
| MPEG-TS | Yes | Yes: H.264, HEVC, MPEG-1 or MPEG-2; AAC, MP3, MP2, Opus, AC-3, E-AC-3, DTS or PCM (SMPTE 302M) |
| MPEG-PS (`.mpg`, `.vob`) | Yes: MPEG-1 or MPEG-2 video; MPEG audio, AC-3, DTS, DVD LPCM; VobSub | No |
| AVI (OpenDML included) | Yes: H.264, HEVC, MPEG-1, MPEG-2, VP8, VP9, AV1, ProRes, Motion JPEG; PCM, MP3, MP2, AAC, AC-3, E-AC-3, DTS | No |
| FLV | Yes: H.264, AAC, MP3, PCM, and Enhanced RTMP's HEVC, AV1, VP9, VP8, Opus, FLAC, AC-3, E-AC-3 and multitrack | Over RTMP only |
| Ogg | Yes: Opus, Vorbis, FLAC | No |
| MP3, AAC, WAV, FLAC | Yes | Audio tracks (`save_audio`) |
| MPEG video (`.m2v`, `.m1v`), AC-3, E-AC-3, DTS (DTS-HD and in WAV too) | Yes | No |

Text subtitle tracks are read from Matroska (SubRip, ASS, WebVTT) and from MP4
(timed text, WebVTT). Picture subtitles are read from Matroska (PGS, VobSub,
DVB), MPEG-TS (PGS, DVB) and MPEG-PS (VobSub); the player shows both kinds.

### Pictures

`Picture`, `Animation` and `telecine convert` handle these. Windows reads
through WIC and macOS through ImageIO; the formats with codecs of their own
below work the same on every system, and Linux uses only those.

| Format | Opened | Saved |
|---|---|---|
| JPEG | Yes | Yes, quality 1 to 100 (90 by default), full colour detail from 90 up; transparency laid over white |
| PNG | Yes, APNG animations included | Yes, with transparency; animations as APNG |
| WebP | Yes, with a decoder of its own: lossy, lossless, transparency, animation | Yes, with an encoder of its own: lossy (VP8) with transparency, lossless (VP8L) at quality 100, still or animated |
| HEIC, HEIF | Yes: the system's codec, else the GPU, else the crate's HEVC decoder (8 and 10-bit, grids, transparency) | Yes: the system's or GPU's HEVC encoder, else an encoder of its own; with transparency, up to 8192 pixels a side |
| AVIF | Yes: the system's codec, else the GPU, else the crate's AV1 decoder (8 and 10-bit, grids, transparency) | Yes: the system's or GPU's AV1 encoder or SVT-AV1 (`svt-av1` feature) up to 8192 pixels a side, else an encoder of its own up to 16384; with transparency |
| GIF | Yes, with a decoder of its own, animation included | Yes, one frame or an animation in up to 255 colours, exact when it has no more |
| BMP | Yes | Yes; transparency laid over white |
| TIFF | Yes | Yes, with transparency |
| JPEG XR | Yes, with a decoder of its own: grey and RGB at every bit depth, tiles, transparency; HDR tone mapped to SDR | Yes, with an encoder of its own: 8-bit, lossy with transparency, lossless at quality 100 |
| JPEG XL | Yes, with a decoder of its own: lossy, lossless, transparency, animation | Yes, with an encoder of its own: lossy (VarDCT), lossless (Modular) at quality 100, still or animated |
| ICO | Yes | No |
| Camera raw | Yes: WIC, ImageIO, or LibRaw on Linux (`libraw23` or `libraw20`, loaded at run time), developed to sRGB | No |

HEIF pictures keep nclx colours and ICC profiles; HDR is tone mapped to SDR.
The crate's HEVC encoder (8-bit 4:2:0 intra, from the H.265 specification)
makes files about 10% smaller than x265's at the same PSNR and about as fast
(12 MP in 2.3 s on 16 threads), so it is used even with the `x265` feature;
4x4 blocks may skip the transform, which saves about a quarter on
screenshots. Its AV1 encoder, with chroma from luma and rate-distortion
chosen levels, makes files about 2% smaller than SVT-AV1's preset 4 and 9%
smaller than preset 6 at the same PSNR, in 2.5 to 4 s for 12 MP on 16
threads.
Pictures are turned by their Exif orientation and converted to sRGB when
opened, and can be cropped, turned and scaled before saving. `telecine
convert` turns any of the animations into another, with the same timing and
loop count.

## Requirements

- Windows 10 1903 or later; Windows 11 24H2 for the lowest capture overhead.
  Process audio capture needs Windows 10 2004.
- A GPU with a video encoder for hardware encoding. AV1 needs an NVIDIA RTX 40,
  AMD RX 7000 or Intel Arc or newer.
- Rust 1.88 or later and the MSVC toolchain.
- macOS 12.3 or later for recording on macOS.
- X11, or Wayland with xdg-desktop-portal and PipeWire, and PulseAudio or
  PipeWire's PulseAudio server for sound, for recording on Linux.
- For GPU video decoding on Linux: the NVIDIA driver (libcuda, libnvcuvid)
  or a VA-API driver (libva with iHD, i965 or Mesa). The CPU decodes
  without them.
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
library, to probe, convert, join, split, detect, repair, record and play files
and to turn videos into pictures and back.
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
telecine convert game.mp4 edit.mp4 --speed 2 --fps 60 --fade-in 1 --fade-out 2 --flip horizontal
telecine convert game.mp4 short.mp4 --fit 1080x1920 --fit-mode crop   # vertical; pad adds bars instead
telecine convert film.mkv clean.mp4 --crop auto --saturation 1.2 --contrast 1.1   # or --grayscale
telecine convert clip.mp4 backwards.mp4 --reverse --loop 3   # played backwards three times
telecine convert game.mp4 voice.mp4 --mix-audio --volume -3dB --channels 1   # game and mic in one track
telecine convert clip.mp4 music.mp4 --replace-audio song.mp3 --audio-offset 5   # or --add-audio
telecine convert clip.mp4 silent.mp4 --copy --no-audio   # --no-video keeps the sound alone
telecine convert clip.mp4 rtmp://live.example.com/app/key   # streams it in real time
telecine join part1.mp4 part2.mkv -o whole.mp4   # --encode --width 1280 for files that differ
telecine split long.mp4 --every 10:00       # long-001.mp4, ...; or --at 5:00,12:30, --size 500, --at-scenes
telecine detect clip.mp4 --json             # silences, black stretches and scene changes
telecine convert talk.mp4 clean.mp4 --trim-silence --normalize   # peak at -1 dBFS; --loudness -14 for EBU R128
telecine convert clip.mp4 tagged.mp4 --copy --title "Trip" --metadata artist=Me
telecine convert film.mp4 film.mkv --copy --add-sub film.tr.srt:tur:default --chapters chapters.txt
telecine convert film.mkv film.srt --sub-track 2   # or .vtt, .ass
telecine convert clip.mp4 hls/stream.m3u8 --copy --hls-time 4   # --hls-fmp4 for MP4 segments
telecine thumbnail clip.mp4 cover.jpg -t 1:05     # or --sheet 4x4 for a contact sheet
telecine frames clip.mp4 out/frame-%04d.png --every 1   # or --fps 2, --format jpg
telecine slideshow cover.jpg --sound song.mp3 -o song.mp4   # or pictures with --duration 3
telecine cover song.mp3 art.jpg             # convert --cover art.jpg puts one in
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

Probing, copying, joining, splitting, repairing and converting pictures and animations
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

The codecs written here name the specifications and code they follow in
their source files.

Noise suppression uses the `nnnoiseless` crate, a Rust port of RNNoise with
its trained model, under the BSD-3-Clause license.

NVENC and NVDEC are loaded from the NVIDIA driver at run time, and on Linux
libva and LibRaw from the system; nothing of them is
distributed. Shipping software that encodes or decodes H.264, HEVC or
AAC can need patent licenses in some countries; that is up to whoever
distributes it.
