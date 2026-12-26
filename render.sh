#!/bin/bash
# Render the film.   ./render.sh SCENE FRAMES [percent of 1280x720, default 150 = 1080p] [samples, default 48]
#   ./render.sh valley 300:720:1        ./render.sh opening 222 50 16
set -e; cd "$(dirname "$0")"; B=${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}; PY=${PYTHON:-/Applications/Blender.app/Contents/Resources/5.2/python/bin/python3.13}
S=$1 F=$2 PCT=${3:-150} SPP=${4:-48}; mkdir -p out/raw out/final
P=(); [ "$S" = valley ] && P=(-P v3/film_patch_flags.py)
DEV=${DEV:-$([ "$(uname)" = Darwin ] && echo METAL || echo OPTIX)} MB=1 "$B" -b --factory-startup scenes/$S.blend "${P[@]}" -P cloud/render_nv.py -- "$PWD/out/raw/" $F $PCT $SPP .03
# colour finishing
CAM=smooth SOFT=.7 "$PY" v3/late/post3_hd.py "$PWD/out/raw/" out/final $F
