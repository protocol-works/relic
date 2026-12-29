### Fixes — TAA Keeps the History of Leaves and Films That Stand Still (`relic-render`)

- While something in the scene moves, TAA no longer drops the history of cutouts that stand still, such as leaves and grates. They flickered; now they are as steady as solid meshes.
- What stands still behind a still translucent mesh without depth writes, such as dust or a pane, keeps its history too. Instances of `InstancedMesh` and `BatchedMesh` are marked in full as before.
- A translucent mesh that disappears leaves less of a ghost if nothing else in view is marked: where it was is marked in that case too.
- Cutouts that bend towards the eye in the wind are marked where they are, not where their mesh rests (`foliage-wind`).
