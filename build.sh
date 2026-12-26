#!/bin/bash
# Build the three scenes of the film.   ./build.sh [opening|tail|valley|all] [quality, default .35]
#   opening  frames 1-299 (except the ones below)   scenes/opening.blend
#   tail     frames 71-117, 121-122                 scenes/tail.blend     same scene with the second version of the tail
#   valley   frames 300-720                         scenes/valley.blend   use with v3/film_patch_flags.py for 300-382
set -e; cd "$(dirname "$0")"; B=${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}; mkdir -p scenes cache
one(){ n=$1; src=$2; d=$PWD/v3/film_$n; rm -rf "$d"; mkdir "$d"
  # every part imports its neighbours by folder: point them at the copy being built
  for f in $src/*.py $3; do sed -E "s#/v3/(late_final2|late_final|late|open_1|open_final|film)'#/v3/film_$n'#g" $f > "$d/$(basename $f)"; done
  "$B" -b --factory-startup -P v3/build3.py -- $Q scenes/$n.blend q.env:.5 q.kumbha:.7 q.ram:.7 cam=smooth mod.hanuman=hanuman_open path="$d" > cache/build_$n.log 2>&1 || { echo "$n FAILED, see cache/build_$n.log"; return 1; }
  grep -E "objects$|saved" cache/build_$n.log; }
Q=${2:-.35}
case ${1:-all} in
  opening) one opening v3/film_src;;
  tail)    one tail v3/film_src v3/film_src_a2/hanuman_open.py;;
  valley)  one valley v3/film_src_b;;
  all)     one opening v3/film_src; one tail v3/film_src v3/film_src_a2/hanuman_open.py; one valley v3/film_src_b;;
  *) echo "unknown part $1"; exit 1;;
esac
