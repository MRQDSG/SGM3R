"""Reproject Point3R addresses from the local coordinates of their anchors."""

import numpy as np
import torch

from .pointer import rigid_transform_points, written_indices


class AnchoredMemory:
    def __init__(self, keyframe_interval, *, incremental=False):
        self.keyframe_interval = keyframe_interval
        self.incremental = incremental
        self.sparse_poses = {}
        self.poses = {}
        self.registered = set()
        self.local = None
        self.owners = None

    def record_write(self, state, frame, native_pose, writes, *, localized):
        anchor = frame // self.keyframe_interval
        if frame % self.keyframe_interval == 0:
            self.poses[anchor] = native_pose
        # A PnP write is already placed in the current sparse map's gauge.
        # Bind it to a published anchor so its first registration is never applied twice.
        if localized and self.registered:
            anchor = max(self.registered)

        positions = state['pos'][0]
        if self.local is None:
            self.local = positions.new_empty((0, 3), dtype=torch.float64)
            self.owners = torch.empty(0, dtype=torch.long, device=positions.device)
        added = len(positions) - len(self.owners)
        if added:
            self.local = torch.cat((self.local, self.local.new_empty((added, 3))))
            self.owners = torch.cat((self.owners, self.owners.new_empty(added)))

        ids = written_indices(writes, positions)
        world_to_local = np.linalg.inv(self.poses[anchor])
        self.local[ids] = rigid_transform_points(positions[ids].double(), world_to_local)
        self.owners[ids] = anchor
        self.image_anchor = anchor
        self.image_local = rigid_transform_points(state['imgpos'][0].double(), world_to_local)

    def seed_sparse_reference(self, map_poses):
        """Start tracking revisions in the current snapshot's sparse gauge."""
        self.sparse_poses = {frame // self.keyframe_interval: pose
                             for frame, pose in map_poses.items()}
        self.registered = set(self.sparse_poses)

    def reproject(self, state, map_poses, *, relocated=None):
        changed = {}
        self.registered = {frame // self.keyframe_interval for frame in map_poses}
        for frame, pose in map_poses.items():
            anchor = frame // self.keyframe_interval
            old = self.poses[anchor]
            if self.incremental:
                prior = self.sparse_poses.get(anchor)
                self.sparse_poses[anchor] = pose
                if prior is None:
                    continue
                pose = pose @ np.linalg.inv(prior) @ old
            if not np.allclose(old, pose, rtol=0, atol=1e-9):
                changed[anchor] = pose
        if not changed:
            return dict(changed_anchors=[], pointer_count=0, image_reprojected=False)

        lookup = np.full(max(self.poses) + 1, -1, dtype=np.int64)
        lookup[list(changed)] = np.arange(len(changed))
        rows = torch.as_tensor(lookup, device=self.owners.device)[self.owners]
        ids = torch.nonzero(rows >= 0, as_tuple=True)[0]
        transforms = torch.as_tensor(np.stack(list(changed.values())), device=self.local.device)
        selected = transforms[rows[ids]]
        world = torch.bmm(selected[:, :3, :3], self.local[ids, :, None]).squeeze(-1)
        positions = state['pos'][0]
        updated = (world + selected[:, :3, 3]).to(positions.dtype)
        if relocated is not None:
            relocated[ids] |= (positions[ids] != updated).any(dim=1)
        positions[ids] = updated

        image_reprojected = self.image_anchor in changed
        if image_reprojected:
            image = state['imgpos'][0]
            image.copy_(rigid_transform_points(self.image_local, changed[self.image_anchor]))
        self.poses.update(changed)
        return dict(changed_anchors=[a * self.keyframe_interval for a in changed],
                    pointer_count=len(ids), image_reprojected=image_reprojected)
