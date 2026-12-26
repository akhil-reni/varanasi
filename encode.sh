#!/bin/bash
# 720 finished frames -> H.264, 1920x1080, 24 fps, silent
set -e; cd "$(dirname "$0")"; [ "$(ls out/final/*.png | wc -l)" -eq 720 ] || { echo "out/final must hold 720 frames"; exit 1; }
ffmpeg -v error -y -framerate 24 -start_number 1 -i out/final/%04d.png -vf "scale=out_color_matrix=bt709:out_range=tv:flags=lanczos+accurate_rnd,format=yuv420p,setsar=1" -c:v libx264 -preset slow -crf 14 -profile:v high -colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv -movflags +faststart -an out/lanka_1080p.mp4
