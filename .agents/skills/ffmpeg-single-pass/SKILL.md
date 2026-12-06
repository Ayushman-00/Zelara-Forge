---
name: ffmpeg-single-pass
description: >-
  Use when building single-pass FFmpeg filter_complex pipelines with sendcmd dynamic crop,
  trim/atrim+concat jump-cuts, ass subtitles, broadcast audio mastering, music ducking, or hardware encoder probing.
---

# FFmpeg Single-Pass Render Pipeline

Collapse jump-cuts, dynamic framing, B-roll, `.ass` captions, hook banner, voice mastering, and music ducking into **one** `ffmpeg` invocation.

## 1. Jump-Cuts (`trim`/`atrim` + `concat`)

- Given kept source intervals `[(s_0, e_0), (s_1, e_1), ...]` from `TimelineMapper`:
  - Video segments: `[0:v]trim=start=s_i:end=e_i,setpts=PTS-STARTPTS[v_i]`
  - Audio segments: `[0:a]atrim=start=s_i:end=e_i,asetpts=PTS-STARTPTS[a_i]`
  - Concatenate: `[v_0][a_0]...[v_k][a_k]concat=n=K:v=1:a=1[vcut][acut]`
- All downstream timestamps (`sendcmd`, B-roll `enable=between(t,...)`, `.ass` captions) **MUST** use `TimelineMapper.map_time(...)` post-jump-cut output timestamps.

## 2. Dynamic Framing with `sendcmd` (Constant `w`/`h`)

- Scale/normalize `[vcut]` height first (e.g. `scale=-2:1920:flags=lanczos`), then drive horizontal pan by updating **only `x`** on a **constant** `crop=w=ih*9/16:h=ih` filter (constant `w` and `h` prevent mid-stream frame-size errors):
  ```text
  [vscaled]sendcmd=f=crop_cmds.txt,crop@cam=w=ih*9/16:h=ih:x=0:y=0[vcrop]
  ```
- Format each line in `crop_cmds.txt` using post-jump-cut timestamps:
  ```text
  0.000 [enter] crop@cam x 420;
  1.200 [enter] crop@cam x 610;
  ```
- Clamp `x` to `[0, scaled_width - crop_width]` before writing `crop_cmds.txt`.

## 3. Captions & Filtergraph Path Escaping

- Burn captions + hook banner in the same pass via:
  ```text
  [vcomp]ass=captions.ass:fontsdir=assets/fonts[vout]
  ```
- On Windows, escape drive colons (`C\:/...`) and backslashes (`/` preferred) inside FFmpeg filter arguments.

## 4. Broadcast Voice Chain & Music `sidechaincompress`

- Process `[acut]` voice first:
  ```text
  [acut]highpass=f=80,afftdn=nf=-25,acompressor=threshold=-18dB:ratio=3:attack=5:release=50,loudnorm=I=-14:TP=-1.5:LRA=11[avoice]
  ```
- If background music is present (`[1:a]`), split `[avoice]` (`asplit=2[av_sc][av_mix]`), duck music with `sidechaincompress`, and mix:
  ```text
  [1:a]volume=0.22[amusic];[amusic][av_sc]sidechaincompress=threshold=0.03:ratio=6:attack=20:release=250[aducked];[av_mix][aducked]amix=inputs=2:duration=first:dropout_transition=2[aout]
  ```

## 5. 1-Frame Null-Mux Hardware Encoder Probing

- Probe candidates in strict order: `h264_nvenc` -> `h264_qsv` -> `h264_amf` -> `h264_videotoolbox`:
  ```text
  ffmpeg -hide_banner -loglevel error -f lavfi -i color=c=black:s=64x64:d=0.1 -frames:v 1 -c:v <encoder> -f null -
  ```
- Use the first encoder that exits `0`; otherwise fall back to:
  `libx264 -preset veryfast -crf 21 -threads 4` (with `-pix_fmt yuv420p -movflags +faststart`).
