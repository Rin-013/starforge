// SPDX-License-Identifier: Apache-2.0
// The avatar's look: the shading a VRM 0.x file cannot carry from the shader she was painted for.
// /look.json (private, in the data folder; {} changes nothing):
//   scale                  the stage is drawn this many times finer than the window (read by main.js)
//   receiveShadow          whether the room's shadows fall on her
//   light: {gain, grey, min, max}  the room's lights reach her as ONE light, as a painter's toon shader has it:
//                          their sum scaled by gain, pulled toward grey (0 keeps its colour, 1 takes it out), its
//                          brightness held between min and max with its hue kept (max 1: no lamp burns her textures
//                          out), and one lit side and one shade side, turned to where most of the light comes from
//   all: {...}, materials: {<material name>: {...}}  per material, the named ones over "all":
//     shade [r, g, b]      the colour of her unlit side, times her texture (sRGB)
//     shift, toony         where the lit side ends (-1..1) and how hard the edge is (0..1)
//     rim [r, g, b], rimPower, rimLift, rimLight   the light on her silhouette; rimLight 1 colours each edge by the
//                          lights on its own side (with "light": held like it, so a lamp beside her tints the edge
//                          that faces it)
//     outline [r, g, b], outlineWidth, outlineLight   her ink line, on the materials whose model file gives them
//                          one: its colour, its width as three-vrm holds it (a VRM 0.x file's _OutlineWidth times
//                          0.01), and how much of the lit surface under it shows through (1: all)
// A colour that one of her expressions also drives is put back by that expression.
import * as THREE from 'three';

const SUM = 'vec3 col = reflectedLight.directDiffuse + reflectedLight.indirectDiffuse;';
const UNIFORM = 'uniform float rimLightingMixFactor;';
const EACH = 'irradiance *= dotNL;';  // once per light, in both of the shader's spellings of that function
const LUMA = 'vec3( 0.2126, 0.7152, 0.0722 )';
const GLOBALS = `
uniform vec4 lookLight;
vec3 lookFrom = vec3( 0.0 );  // where her light comes from: each light's direction, weighted by its brightness
vec2 lookLit = vec2( 0.0 );  // that brightness: what the room's shadows let through, and all of it
vec3 lookSide = vec3( 0.0 );  // the light that falls on this side of her, for her rim
vec3 lookHeld( vec3 light ) {  // gain, then its brightness held between min and max with its hue kept
  light *= lookLight.x * 0.3183098861837907;  // 1 / pi, as the shader's own lights are scaled
  float lum = max( dot( light, ${LUMA} ), 1e-4 );
  float knee = 0.75 * lookLight.w, room = lookLight.w - knee;  // the last quarter below max bends over softly
  float held = min( lum, knee ) + room * ( 1.0 - exp( - max( lum - knee, 0.0 ) / room ) );
  return light * max( held, lookLight.z ) / lum;
}`;
const GATHER = `
    { float w = dot( directLight.color, ${LUMA} );
      lookFrom += w * directLight.direction;
      lookLit += w * vec2( shadow, 1.0 );
      lookSide += directLight.color * max( dotNL, 0.0 ); }`;
const ONE_LIGHT = `
  { vec3 light = lookHeld( reflectedLight.directSpecular );  // all the light that reaches her here
    light = mix( light, vec3( dot( light, ${LUMA} ) ), lookLight.y );
    float lit = 1.0;
    if ( lookLit.y > 1e-4 && dot( lookFrom, lookFrom ) > 1e-8 ) {
      lit = getShading( dot( normal, normalize( lookFrom ) ), lookLit.x / lookLit.y, material.shadingShift );
    }
    col = light * mix( material.shadeColor, material.diffuseColor, lit );
    reflectedLight.directSpecular = PI * lookHeld( lookSide ); }  // from here on the shader uses it for her rim only`;

const colour = (rgb) => new THREE.Color().setRGB(rgb[0], rgb[1], rgb[2], THREE.SRGBColorSpace);

function oneLight(material, light) {
  const compile = material.onBeforeCompile, key = material.customProgramCacheKey;
  material.onBeforeCompile = (shader, renderer) => {
    compile.call(material, shader, renderer);
    const f = shader.fragmentShader;
    if (!f.includes(SUM) || !f.includes(UNIFORM) || !f.includes(EACH)) {
      throw new Error('look.js no longer fits this three-vrm: the MToon shader has changed');
    }
    shader.uniforms.lookLight = { value: light };
    shader.fragmentShader = f.replace(UNIFORM, UNIFORM + GLOBALS).replaceAll(EACH, EACH + GATHER).replace(SUM, SUM + ONE_LIGHT);
  };
  material.customProgramCacheKey = () => `${key.call(material)},lookLight`;
}

export function applyLook(vrm, look) {
  const light = look.light && new THREE.Vector4(look.light.gain ?? 1, look.light.grey ?? 0, look.light.min ?? 0, look.light.max ?? 1e6);
  const done = new Set();  // several meshes share one material
  vrm.scene.traverse((mesh) => {
    if (!mesh.isMesh) return;
    for (const m of [mesh.material].flat()) {
      if (!m.isMToonMaterial) continue;
      if (look.receiveShadow !== undefined) mesh.receiveShadow = look.receiveShadow;
      if (done.has(m)) continue;
      done.add(m);
      const set = { ...look.all, ...look.materials?.[m.name.replace(' (Outline)', '')] };
      if (set.shade) m.shadeColorFactor.copy(colour(set.shade));
      if (set.shift !== undefined) m.shadingShiftFactor = set.shift;
      if (set.toony !== undefined) m.shadingToonyFactor = set.toony;
      if (set.rim) m.parametricRimColorFactor.copy(colour(set.rim));
      if (set.rimPower !== undefined) m.parametricRimFresnelPowerFactor = set.rimPower;
      if (set.rimLift !== undefined) m.parametricRimLiftFactor = set.rimLift;
      if (set.rimLight !== undefined) m.rimLightingMixFactor = set.rimLight;
      if (set.outline) m.outlineColorFactor.copy(colour(set.outline));
      if (set.outlineWidth !== undefined) m.outlineWidthFactor = set.outlineWidth;
      if (set.outlineLight !== undefined) m.outlineLightingMixFactor = set.outlineLight;
      if (light) oneLight(m, light);
      m.needsUpdate = true;
    }
  });
}
