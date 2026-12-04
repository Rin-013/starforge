# Character production and technical-art plan

## Modular wardrobe data contract
Use one independent asset per piece, plus variants. Slots: body, face, eyes, hair_front, hair_back, hair_accessory, collar, corset, bodice, blouse, sleeve_left, sleeve_right, glove, shorts, skirt_inner, skirt_outer, stockings, boot_left, boot_right, cape, sash, bow, shoulder_armor, feather, chain, buckle, trim, embroidery, jewelry. Keep fabric layers physically separate. Store authored mesh, UVs, material slots, weights, source/license, size in metres, attachment bones, fitting landmarks, garment layer, collision thickness, stretch and bend parameters, and optional morph targets.

Example local manifest (not a claim that a mesh exists):
```json
{"id":"original-corset-001","slot":"corset","source":"original","license":"Apache-2.0 or artist-approved asset license","mesh":"corset.blend","units":"m","attachment_bones":["spine","chest"],"layer":2,"material_slots":["silk_outer","lining","gold_trim"],"fit_landmarks":["bust","waist","underbust"],"status":"prototype"}
```

Never store licensed original downloads inside the public repo. Track creator, upstream URL, exact license, attribution, version/hash, commercial/derivative/redistribution permissions and review decision per asset.

## Construction
1. Preserve the original character head and hairstyle; establish a reusable neutral body, landmarks, rig and measurements.
2. Import/author base garments; fit using landmarks and cage deformation, with collision-aware shrinkwrap only for tight layers. Drape loose cloth from 2D patterns with seams and gravity. Avoid skin-tight projection for floating skirts and sleeves.
3. Add construction detail: seam allowances or visible stitched seams, hem thickness, overlapping panels, darts, folded collars, underlayers, distinct heel and outsole, sculpted bow folds, feather shaft and overlapping vanes, raised metallic ornament geometry. Keep simulation proxy and render mesh separate.
4. UV unwrap and bake normal/roughness detail; inspect silhouette, edge thickness, contact shadows, material separation. Skin, satin, leather, chiffon, metal and embroidery must have distinct response.
5. Transfer weights from the body, then correct garment-specific weights and corrective shape keys. Pin garment anchors; use cloth simulation for free portions. Test arm raise, elbow bend, sit, walk, turn and head motion. Export VRM/GLB with material fallback; preserve Blender source.
6. Validate against Starforge VRM profile and canonical 21-joint mapping, metres, right-handed Z-up/+Y-front internal convention; adapt exporter coordinates explicitly. VRM MToon cannot preserve every custom shader, so keep optional engine-native material definitions.

## Research tasks (independent implementations)
- Fabric stretch: compare rest/deformed edge lengths, aggregate anisotropic warp/weft strain; expose tension map to shader. Implement cloth alpha/sheens as original response curves; test under controlled lighting.
- Wrinkles: pose-driven corrective blend shapes and stress-driven detail normals; compare elbow/waist fold direction.
- Contact: signed-distance/capsule collision and soft corrective shape keys; test garment clearance before attempting two-way soft body coupling.
- Cloth: start with Newton hanging-cloth example, pinned skirt panel; benchmark stretch/bend compliance, damping, substeps, self-collision, frame time. Use PBD reference externally.
- Tearing: optional isolated experiment with seam constraint breakage, split topology and thread effects; not required for first wardrobe.
- Hair: anisotropic highlights, layered cards/strands, spring bones and collision; keep face clear.
- Eyes: layered iris, corneal highlight and controlled depth effect; compare light-angle sweeps.
- Lighting: compare same pose/camera/light in Blender EEVEE and Unity; don't infer quality from differing lighting setups.

## Quality gates
- Original character identity remains intact; no benchmark game geometry or textures used.
- Front, side, back and close-up renders, consistent framing and light; visually inspect seam and hem thickness, bow folds, boots, skin/clothing separation.
- No major visible intersections through representative poses; test each garment separately and full outfit.
- Record triangles, material count, texture dimensions, VRM size, clipping observations and measured frame times on target GPU. Do not claim real-time performance until profiled.
- Export test in Starforge; ensure expression morphs, spring bones and material fallback still function.

## Initial milestone
One complete original outfit with structured corset, layered skirt, separate sleeves, constructed boots and satin sash; a second outfit reuses components and changes the silhouette. Only then scale to a modular library. No paid tools required for this milestone, although achieving AAA fidelity requires iteration and artist-quality geometry.
