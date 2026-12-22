// SPDX-License-Identifier: Apache-2.0
// The stage's cameras (stage axes: +Y up, +Z toward the audience) and the viewer's own turn, tilt, height and zoom on
// top of the one in use.
import * as THREE from 'three';

export const CAMS = {
  wide: { fov: 38, pos: [0, 1.4, 6.0], look: [0, 0.97, -0.8] },
  follow: { fov: 30, dist: 3.9, height: 1.15, lookY: 0.82 },
  close: { fov: 26, dist: 1.7, height: 1.4, lookY: 1.28 },
  portrait: { fov: 17, dist: 1.42, height: 1.38, lookY: 1.357 },
  // one with a yaw (degrees, her left positive) stands that far round her and goes wherever she goes: a plug-in's own
};
const EASE = 2.5;  // per second: how fast a camera comes after her; one that shows under a metre either way comes faster
const LEVEL = { yaw: 0, pitch: 0, lift: 0, zoom: 1 };
const { clamp, DEG2RAD: RAD } = THREE.MathUtils;

export function stageCamera(camera, name) {
  const pos = new THREE.Vector3(), look = new THREE.Vector3(), goalPos = new THREE.Vector3(), goalLook = new THREE.Vector3();
  const arm = new THREE.Spherical(), out = new THREE.Vector3();
  let snap = true;
  const self = {
    name: CAMS[name] ? name : 'wide',
    turned: { ...LEVEL },
    use(next) {
      self.name = next;
      self.level();
      snap = true;
    },
    level() { Object.assign(self.turned, LEVEL); },
    turn(yaw, pitch) {
      self.turned.yaw += yaw;
      self.turned.pitch = clamp(self.turned.pitch + pitch, -1.4, 1.4);
    },
    rise(metres) { self.turned.lift = clamp(self.turned.lift + metres, -1.2, 1.2); },
    zoom(factor) { self.turned.zoom = clamp(self.turned.zoom * factor, 0.15, 2.5); },
    update(dt, her) {
      const cam = CAMS[self.name];
      if (cam.pos) {
        goalPos.fromArray(cam.pos);
        goalLook.fromArray(cam.look);
      } else {
        goalLook.set(her.x, cam.lookY, her.z);
        goalPos.set(her.x * 0.85, cam.height, her.z + cam.dist);
        if (cam.yaw !== undefined) goalPos.set(her.x, cam.height, her.z).addScaledVector(out.set(Math.sin(cam.yaw * RAD), 0, Math.cos(cam.yaw * RAD)), cam.dist);
      }
      const shown = cam.pos ? 1 : Math.tan((cam.fov / 2) * RAD) * cam.dist * self.turned.zoom;  // m from her to the frame's edge
      const k = snap ? 1 : 1 - Math.exp(-EASE * Math.max(1, 1 / shown) * dt);
      pos.lerp(goalPos, k);
      look.lerp(goalLook, k);
      snap = false;
      camera.fov = cam.fov;
      camera.updateProjectionMatrix();
      camera.position.copy(pos);
      const { yaw, pitch, lift, zoom } = self.turned;
      if (yaw || pitch || lift || zoom !== 1) {  // round the point it looks at, never under the floor
        if (cam.pos) out.set(her.x, look.y, her.z).lerp(look, clamp(zoom, 0, 1));  // the wide one closes in on her
        else out.copy(look);
        out.y += lift;
        arm.setFromVector3(goalPos.subVectors(pos, look));
        arm.theta += yaw;
        arm.phi = clamp(arm.phi - pitch, 0.08, Math.PI - 0.08);
        arm.radius *= zoom;
        camera.position.setFromSpherical(arm).add(out);
        camera.position.y = Math.max(camera.position.y, 0.05);
        camera.lookAt(out);
      } else camera.lookAt(look);
    },
  };
  return self;
}
