"""Unity interchange tests; fixtures persist inside the workspace, no cleanup."""
import hashlib
from io import BytesIO
import json
import struct
from pathlib import Path
import unittest
from uuid import uuid4
import zipfile

import numpy as np

from starforge.props.unity_bridge import (
    export_unity_scene_bundle, validate_unity_scene_bundle, zup_to_unity_pos, zup_to_unity_quat,
)

from starforge.project import ENGINE, ROOT


class TestUnityBridge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture_root = ROOT / 'output/engine-tests/unity-bridge' / uuid4().hex
        cls.fixture_root.mkdir(parents=True)

    def fixture(self, *, unity=False, dtype='<f4', fortran=False, native_header=False, manifest_changes=None, optional=None):
        directory = self.fixture_root / uuid4().hex
        directory.mkdir()
        arrays = dict(times=np.arange(3, dtype=dtype) / 24,
            root_position=np.zeros((3, 3), dtype=dtype),
            joint_local_quat=np.tile(np.array([0, 0, 0, 1], dtype=dtype), (3, 2, 1)),
            parent_indices=np.array([-1, 0], dtype=np.int32),
            rest_positions=np.zeros((2, 3), dtype='<f4'),
            rest_quats=np.tile(np.array([0, 0, 0, 1], dtype='<f4'), (2, 1)))
        if unity:
            arrays['root_pos'] = arrays['root_position'].copy()
            arrays['expressions'] = np.zeros((3, 0), dtype=dtype)
        if fortran:
            arrays['joint_local_quat'] = np.asfortranarray(arrays['joint_local_quat'])
        manifest = dict(schema_version='1.0.0', fps=24., num_frames=3, duration_seconds=2/24,
            units=dict(time='seconds', length='meters'),
            coordinate_frame=dict(handedness='right', up='+Z', front='+Y', right='+X'),
            quat_order='xyzw', rotation_semantics='rest_relative_local', npz_file='motion_cache.npz',
            joint_names=['hips', 'head'], parent_indices=[-1, 0], vrm_bone_map=dict(hips='hips', head='head'),
            expression_names=[], contact_names=[], metadata={})
        manifest.update(manifest_changes or {})
        if native_header:
            buffer = BytesIO()
            np.savez_compressed(buffer, **arrays)
            with zipfile.ZipFile(buffer) as original, zipfile.ZipFile(directory / 'motion_cache.npz', 'w') as target:
                for name in original.namelist():
                    target.writestr(name, original.read(name).replace(b"'<f4'", b"'=f4'", 1))
        else:
            np.savez_compressed(directory / 'motion_cache.npz', **arrays)
        (directory / 'motion_manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
        for name, data in (optional or {}).items():
            (directory / name).write_text(json.dumps(data), encoding='utf-8')
        return directory

    def test_coordinates_match_unity_and_roundtrip(self):
        pos = np.array([1., 2., 3.])
        self.assertTrue(np.array_equal(zup_to_unity_pos(pos), [1, 3, 2]))
        self.assertTrue(np.array_equal(zup_to_unity_pos(zup_to_unity_pos(pos)), pos))
        quat = np.array([.1, .2, .3, .4])
        converted = zup_to_unity_quat(quat)
        self.assertAlmostEqual(float(np.linalg.norm(converted)), 1)
        self.assertTrue(np.allclose(converted, np.array([-.1, -.3, -.2, .4])/np.linalg.norm(quat)))
        self.assertTrue(np.allclose(zup_to_unity_quat(converted), quat/np.linalg.norm(quat)))
        self.assertTrue(np.array_equal(zup_to_unity_quat([0, 0, 0, 0]), [0, 0, 0, 1]))

    def test_nonfinite_coordinates_rejected(self):
        for fn, value in [(zup_to_unity_pos, [1, 2, np.nan]), (zup_to_unity_quat, [0, 0, 0, np.inf])]:
            with self.subTest(fn=fn.__name__), self.assertRaises(ValueError): fn(value)

    def test_unity_bundle_valid(self):
        report = validate_unity_scene_bundle(self.fixture(unity=True))
        self.assertEqual(report['num_frames'], 3)
        self.assertEqual(report['unity_arrays']['root_pos']['dtype'], '<f4')

    def test_canonical_cache_requires_export_alias(self):
        with self.assertRaisesRegex(ValueError, 'root_pos'):
            validate_unity_scene_bundle(self.fixture())

    def test_export_converts_without_touching_source(self):
        source = self.fixture(dtype='<f8', fortran=True)
        before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir()}
        out = self.fixture_root / uuid4().hex
        export_unity_scene_bundle(source, out)
        self.assertEqual(before, {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir()})
        validate_unity_scene_bundle(out)
        with np.load(out / 'motion_cache.npz') as data:
            self.assertTrue(np.array_equal(data['root_pos'], data['root_position']))
            self.assertEqual(data['expressions'].shape, (3, 0))
        with self.assertRaises(FileExistsError): export_unity_scene_bundle(source, out)

    def test_float64_and_big_endian_rejected_by_unity_contract(self):
        for dtype in ['<f8', '>f4']:
            with self.subTest(dtype=dtype), self.assertRaisesRegex(ValueError, '<f4'):
                validate_unity_scene_bundle(self.fixture(unity=True, dtype=dtype))

    def test_fortran_float32_rejected(self):
        with self.assertRaisesRegex(ValueError, 'C-order'):
            validate_unity_scene_bundle(self.fixture(unity=True, fortran=True))

    def test_native_endian_literal_is_not_mistaken_for_csharp_compatible_header(self):
        with self.assertRaisesRegex(ValueError, '<f4'):
            validate_unity_scene_bundle(self.fixture(unity=True, native_header=True))

    def test_absolute_traversal_and_windows_drive_paths_rejected(self):
        for value in ['/outside/cache.npz', '../cache.npz', 'C:\\outside\\cache.npz', '..\\cache.npz']:
            with self.subTest(path=value), self.assertRaises(ValueError):
                validate_unity_scene_bundle(self.fixture(unity=True, manifest_changes=dict(npz_file=value)))

    def test_nested_optional_paths_rejected(self):
        source = self.fixture(unity=True, optional={'lighting_rig.json': dict(lights=[], world={}, metadata={'texture_path': '../outside.png'})})
        with self.assertRaisesRegex(ValueError, 'Unsafe'):
            validate_unity_scene_bundle(source)

    def test_optional_light_and_shot_structures_validated(self):
        for optional in [{'lighting_rig.json': {}}, {'shot_plan.json': {'decisions': []}}]:
            with self.subTest(optional=optional), self.assertRaises(ValueError):
                validate_unity_scene_bundle(self.fixture(unity=True, optional=optional))
        source = self.fixture(optional={'lighting_rig.json': dict(lights=[], world={}),
            'shot_plan.json': dict(decisions=[dict(time=0., preset_name='wide')])})
        out = export_unity_scene_bundle(source, self.fixture_root / uuid4().hex)
        self.assertEqual(len(validate_unity_scene_bundle(out)['optional_files']), 2)

    def test_optional_prop_assets_are_verified_and_copied_intact(self):
        source = self.fixture()
        ply = b'ply\nformat binary_little_endian 1.0\nelement vertex 1\nproperty float x\nend_header\n' + struct.pack('<f', 0)
        document = json.dumps(dict(asset=dict(version='2.0'), meshes=[], nodes=[])).encode()
        document += b' ' * (-len(document) % 4)
        glb = struct.pack('<4sIIII', b'glTF', 2, 20 + len(document), len(document), 0x4E4F534A) + document
        (source / 'fixture.ply').write_bytes(ply)
        (source / 'fixture.glb').write_bytes(glb)
        prop = dict(prop_id='fixture', gaussian_ply='fixture.ply', mesh_glb='fixture.glb',
            provenance=dict(source_image='fixture.png', source_license='CC0', source_credit='Procedural test fixture'),
            sha256={'fixture.ply': hashlib.sha256(ply).hexdigest(), 'fixture.glb': hashlib.sha256(glb).hexdigest()})
        (source / 'prop_manifest.json').write_text(json.dumps(prop), encoding='utf-8')
        out = export_unity_scene_bundle(source, self.fixture_root / uuid4().hex)
        self.assertEqual((out / 'fixture.ply').read_bytes(), ply)
        self.assertEqual((out / 'fixture.glb').read_bytes(), glb)
        self.assertIn('prop_manifest.json', validate_unity_scene_bundle(out)['optional_files'])

    def test_export_cannot_write_inside_source(self):
        source = self.fixture()
        with self.assertRaisesRegex(ValueError, 'source bundle'):
            export_unity_scene_bundle(source, source / 'new_output')

    def test_bridge_code_is_show_agnostic(self):
        code = (ENGINE / 'props/unity_bridge.py').read_text(encoding='utf-8').lower()
        for name in ('demo show', 'demo_show', '"demo_sports"', "'demo_sports'"):
            self.assertNotIn(name, code)


if __name__ == '__main__':
    unittest.main()
