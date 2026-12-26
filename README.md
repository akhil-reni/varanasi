# Varanasi: a Lanka battle shot in Blender

A 30-second, one-take shot (720 frames, 1080p) built with Python in Blender 5.2 and rendered in Cycles. It was made with Claude Code.

This is a **fan recreation** of a scene from the *Varanasi* teaser. All rights to the original belong to its makers. The camera path, poses, timing and colour curves were fitted to the teaser; none of its picture or sound is in this repo. The characters are original designs.

![Hanuman: skeleton, clay, final](docs/hanuman_skeleton_clay_final.jpg)
![The living tower and Kumbhakarna](docs/frame_0560.jpg)

| | |
|---|---|
| ![Skeletons](docs/three_skeletons.jpg) | ![Kumbhakarna](docs/kumbhakarna_lean_to_giant.jpg) |
| ![Vanara army](docs/vanara_army.jpg) | ![Ram](docs/ram.jpg) |

## What is not in this repo

**A fresh clone cannot build the film by itself.** The code and small data are here. The baked data (about 6 GB: body, cloth and hair caches, the army, trees, props) is too large for GitHub and has to be added:

| Folder or file | Contents |
|---|---|
| `lib/*.blend`, `lib/*.pc2`, `lib/*.npz`, `lib/*.npy` | baked characters, army, landscape, props |
| `lib/look/cloud.exr`, `lib/look/fire{A,B,C}.exr` | sky and fire textures |
| `v3/late/hanuman_open_frozen/cache`, `v3/late/hanuman_open_v2/cache` | Hanuman's final motion |
| `assets/` | Poly Haven models and textures, listed in [CREDITS.md](CREDITS.md) |

Many of the scripts that made this data are in `lib/`, but there is no single command that regenerates all of it. The teaser itself is not included, so the scripts that fit to it will not run without your own copy.

## Use

Needs Blender 5.2 with the MPFB (MakeHuman) extension, and ffmpeg. Tested on an Apple M5 with 32 GB; the final was rendered on an Nvidia GPU.

```bash
./build.sh all                     # build the three scenes, about 2-3 minutes each
./render.sh valley 560 50 12       # quick test frame: frame, percent of 720p, samples
./render.sh opening 1:70:1         # full quality 1080p
./render.sh tail    71:117:1
./render.sh opening 118:120:1
./render.sh tail    121:122:1
./render.sh opening 123:299:1
./render.sh valley  300:720:1
./encode.sh                        # 720 frames to MP4
```

On Linux set `BLENDER` and `PYTHON` to your Blender and its Python. In the finished film a few frames around 606-630 and 698-712 were also cross-faded (`tools/fades.py`) to hide small light changes between render sessions.

## Where things are

| Path | What |
|---|---|
| `v3/build3.py` | puts the whole scene together |
| `v3/film_src/`, `v3/film_src_b/` | film versions of landscape, fire, army, light, Hanuman, Kumbhakarna: frames 1-299 and 300-720 |
| `v3/film_src_a2/` | second version of Hanuman's tail |
| `v3/mh.py` | bodies and the 163-bone rig |
| `v3/hanuman.py`, `v3/ram.py`, `v3/props.py` | heroes, weapons, jewellery, chariot, flags |
| `v3/skin3*.py`, `v3/vhead*.py` | skin, fur, hair, faces |
| `v3/sculta/` | source models for props and temples ([Sculta](https://github.com/wrong-nebula/sculta)) |
| `v2/cam2_smooth.py` | the camera |
| `v3/late/post3_hd.py` | colour finishing |
| `lib/` | scripts that fit and bake characters, army, sky and fire |
| `social/src/` | skeleton and clay pictures |

## Credits

See [CREDITS.md](CREDITS.md): MakeHuman, Poly Haven, CMU motion capture, Sculta.
