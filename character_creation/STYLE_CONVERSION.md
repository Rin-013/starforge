# Free style-conversion candidates

No paid tools or custom foundation-model training are required for these experiments. Public code/download availability does not establish commercial rights for weights, dependencies, sample assets or outputs.

| Project | Free source | Scope |
|---|---|---|
| StableGen | https://github.com/sakalond/StableGen | GPL-3.0 Blender addon, local ComfyUI, reference-guided texture editing |
| Texturizer | https://github.com/cocktailpeanut/texturizer | Public local app, existing rigged GLB retexture mode; verify underlying model terms |
| Paint3D | https://github.com/OpenTexture/Paint3D | Apache-2.0 code, pretrained lighting-less UV texturing; checkpoint terms separate |
| StableProjectorz | https://stableprojectorz.com/ | Free AGPL-3.0 app, multiview projection |
| Hunyuan3D-Paint 2.1 | https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1 | Downloadable PBR texturing model, community license; stock texture inference requires 21 GB VRAM |
| GeoStyle | https://github.com/changwoonchoi/GeoStyle | Public research implementation, image-guided geometry stylization, per-style optimization; license unconfirmed |
| Text2Mesh | https://github.com/threedle/text2mesh | Public research implementation, text-driven geometry and color optimization |

## First experiment
1. Duplicate the original rigged character and isolate one garment. Render calibrated front/back/side views.
2. Use an authorized reference image and StableGen masked editing or Paint3D. Texturizer must use texture_mode=ai and preserve_rig=true; its default geometry generation is not appropriate.
3. Reproject/bake onto original UVs. Retain material masks, original vertex order, faces, skeleton, skin weights, expression morphs, and hair/face.
4. Compare identical poses and lighting. Check seams, rear views, texture bleed, animation and clipping. Add physically modeled seams, hems and ornaments where texture editing cannot improve silhouette.
5. Only test geometry stylization after license review, preserving vertex correspondence and validating morph deltas and joints.

On a 16 GB GPU start with lighter/offloaded workflows. Two GPUs do not automatically pool VRAM. Do not assume a pretrained full-body rig-preserving geometry converter exists. These are candidates, not a tested integrated converter.
