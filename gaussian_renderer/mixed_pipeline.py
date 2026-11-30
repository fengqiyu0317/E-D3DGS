"""Two Gaussian slots: Raster(t) + Deform(t+1) in the same physical CUDA CTA.

The checkpoint and base Gaussians must stay fixed for a pipeline's lifetime.
Use on one CUDA stream, under no_grad/inference_mode. Returned images own their
storage; diagnostic deformed parameters refer to a reusable slot (clone to keep).
"""
import math
import json
import gzip
from itertools import accumulate

import torch

from scene.fused_deformation import FusedDeformationInference
from utils.profiling_utils import nvtx_range
from gaussian_renderer.mixed_scheduling import view_key, model_hash


class MixedRenderPipeline:
    def __init__(self, pc, pipe, background, iteration, num_down_emb_c=30,
                 num_down_emb_f=30, cam_no=None, scaling_modifier=1.0,
                 persistent_blocks=None, split_deform_tail=True,
                 raster_groups=None, deform_groups=None, mixed_deform_tiles=-1,
                 mixed_deform_fraction=None, deform_per_raster=None, mapping="legacy"):
        if torch.is_grad_enabled():
            raise RuntimeError("mixed rendering is inference-only; use torch.no_grad()")
        if pipe.compute_cov3D_python or pipe.convert_SHs_python:
            raise ValueError("mixed rendering requires CUDA covariance and SH conversion")
        ratio = tuple(map(int,getattr(pipe,"mixed_ratio","1:1").split(":")))
        raster_groups = ratio[0] if raster_groups is None else raster_groups
        deform_groups = ratio[1] if deform_groups is None else deform_groups
        persistent_blocks = (getattr(pipe,"mixed_persistent_blocks",0)
                             if persistent_blocks is None else persistent_blocks)
        mixed_deform_fraction = (getattr(pipe,"mixed_deform_fraction",-1.0)
                                 if mixed_deform_fraction is None else mixed_deform_fraction)
        deform_per_raster = (getattr(pipe,"mixed_deform_per_raster",-1.0)
                             if deform_per_raster is None else deform_per_raster)
        if (raster_groups,deform_groups) not in ((1,1),(1,2),(2,1)):
            raise ValueError("supported group ratios are 1:1, 1:2, 2:1")
        if persistent_blocks < 0:
            raise ValueError("persistent_blocks must be nonnegative")
        if mixed_deform_tiles < -1 or not (mixed_deform_fraction == -1 or 0 <= mixed_deform_fraction <= 1):
            raise ValueError("use tile count >= -1 and fraction -1 (auto) or [0,1]")
        if not math.isfinite(deform_per_raster) or (deform_per_raster < 0 and deform_per_raster != -1):
            raise ValueError("Deform/Raster quota must be -1 (auto) or nonnegative")
        self.prepared = FusedDeformationInference(pc._deformation, iteration,
                                                  num_down_emb_c,num_down_emb_f,cam_no)
        self.backend = self.prepared.backend
        self.base = [pc.get_xyz,pc._scaling,pc._rotation,pc._opacity,pc.get_features]
        self.embeddings = pc.get_embedding
        self.slots = [[torch.empty_like(x) for x in self.base] for _ in range(2)]
        self.background = background
        self.degree = pc.active_sh_degree
        self.scale_modifier = scaling_modifier
        self.persistent_blocks = persistent_blocks
        self.split_deform_tail = split_deform_tail
        self.raster_groups,self.deform_groups = raster_groups,deform_groups
        self.mixed_deform_tiles = mixed_deform_tiles
        self.mixed_deform_fraction = mixed_deform_fraction
        self.deform_per_raster = deform_per_raster
        self.mapping = mapping
        self.selected_mode = 'mixed'
        self._schedules = {}
        self._empty_schedule = torch.empty((0,2),device=self.embeddings.device,dtype=torch.int32)
        self._current_schedule = self._empty_schedule
        self._active = False
        self._saved_schedules = {}

    def load_work_counts(self, path):
        """Load the all-mixed tile counts for the calibrated Orin checkpoint."""
        with gzip.open(path, "rt") as handle:
            profile = json.load(handle)
        device = self.embeddings.device
        if (profile["device_name"] != torch.cuda.get_device_name(device) or
                profile["device_capability"] != list(torch.cuda.get_device_capability(device)) or
                profile["gaussians"] != len(self.embeddings) or profile["model_sha256"] != model_hash(self)):
            raise ValueError("Measured work table requires the calibrated Orin and flame_steak checkpoint. "
                             "Use --schedule uniform for a different workload.")
        self._saved_schedules = profile["counts"]

    def tile_policy(self, width, height):
        raster = ((width+15)//16)*((height+15)//16)
        deform = (self.embeddings.shape[0]+15)//16
        default_blocks = (raster+self.raster_groups-1)//self.raster_groups
        blocks = min(self.persistent_blocks,default_blocks) if self.persistent_blocks else default_blocks
        capacity = default_blocks*self.deform_groups
        mixed = self.mixed_deform_tiles
        if mixed < 0 and self.deform_per_raster >= 0:
            mixed = min(deform,math.floor(raster*self.deform_per_raster))
        if mixed < 0 and self.mixed_deform_fraction >= 0:
            mixed = math.ceil(deform*self.mixed_deform_fraction)
        if mixed < 0:
            mixed = capacity if self.split_deform_tail and deform > 2*capacity else deform
        if not 0 <= mixed <= deform:
            raise ValueError("mixed Deform tile count exceeds the Gaussian count")
        return dict(raster_tiles=raster,deform_tiles=deform,physical_blocks=blocks,
                    mixed_deform_tiles=mixed,standalone_deform_tiles=deform-mixed)

    def schedule_key(self, view):
        p = self.tile_policy(view.image_width,view.image_height)
        return (self.raster_groups,self.deform_groups,p['physical_blocks'],p['mixed_deform_tiles'],self.mapping)

    def set_deform_schedule(self, view, ranges):
        """Install a qualified CPU partition; validate coverage before GPU upload."""
        key = self.schedule_key(view)
        ranges = torch.as_tensor(ranges,dtype=torch.int64,device='cpu')
        if tuple(ranges.shape) != (key[2]*key[1],2):
            raise ValueError("one work range is required per Deform group")
        if (ranges[0,0] != 0 or ranges[-1,1] != key[3] or
                (ranges[:,1] < ranges[:,0]).any() or
                (ranges[1:,0] != ranges[:-1,1]).any()):
            raise ValueError("Deform work ranges must partition [0,mixed_tiles) exactly")
        self._schedules[id(view)] = (key,ranges.to(device=self.embeddings.device,dtype=torch.int32))

    def resources(self):
        return self.backend.mixed_resources(self.raster_groups,self.deform_groups,self.mapping == 'legacy')

    def prepare_raster(self, view, state):
        if view.image_width is None or view.image_height is None:
            # Video cameras can have dimensions without loading any GT image.
            view.set_image()
        with nvtx_range("mixed/raster_prefix"):
            saved = self._saved_schedules.get(view_key(view))
            if saved is not None and id(view) not in self._schedules:
                ends = list(accumulate(saved))
                self.set_deform_schedule(view, list(zip([0] + ends[:-1], ends)))
            if self.mapping == 'measured' and id(view) not in self._schedules:
                raise ValueError("measured scheduling requires offline calibration for this view")
            entry = self._schedules.get(id(view))
            if self.mapping == 'measured' and entry[0] != self.schedule_key(view):
                raise ValueError("measured work table does not match the current group/grid/quota")
            self._current_schedule = (entry[1] if entry and entry[0] == self.schedule_key(view)
                                      else self._empty_schedule)
            return self.backend.raster_prepare(
                state,view.world_view_transform.contiguous(),
                view.full_proj_transform.contiguous(),view.camera_center.contiguous(),
                view.image_width,view.image_height,math.tan(view.FoVx*0.5),
                math.tan(view.FoVy*0.5),self.degree,self.scale_modifier)

    def prepare_time(self, view):
        timestamp = torch.tensor(view.time,device=self.embeddings.device,dtype=torch.float32)
        with nvtx_range("mixed/time_prefix"):
            self.prepared.prepare_time(timestamp)

    def launch_mixed(self, raster, image, output):
        p = self.prepared
        policy = self.tile_policy(image.shape[2],image.shape[1])
        self.backend.mixed_forward(raster,self.background,image,self.base,self.embeddings,
                                   p.weights,p.frame_bias,output,p.branches,p.heads,
                                   p.coefficient,p.delayed_coefficient,self.persistent_blocks,
                                   self.split_deform_tail,self.raster_groups,self.deform_groups,
                                   policy['mixed_deform_tiles'],self._current_schedule,self.mapping == 'legacy')

    def profile_leaf_costs(self, view, following, repeats=3):
        """Median per-tile SM clocks, measured offline with real frame inputs."""
        self.prepare_time(view)
        state = self.prepared.forward_prepared(self.base,self.embeddings)
        raster = self.prepare_raster(view,state)
        self.prepare_time(following)
        image = torch.empty((3,view.image_height,view.image_width),device=self.embeddings.device)
        output = [torch.empty_like(x) for x in self.base]
        p = self.prepared
        samples = [self.backend.profile_leaves(raster,self.background,image,self.base,self.embeddings,
                    p.weights,p.frame_bias,output,p.branches,p.heads,p.coefficient,p.delayed_coefficient)
                   for _ in range(repeats)]
        return [torch.stack([sample[i] for sample in samples]).median(dim=0).values.cpu()
                for i in (0,1)]

    def render(self, views, mode=None, diagnostics=False):
        """Yield ordered results; prime frame 0, fuse transitions, drain last.

        `serial` runs identical preparation and fast Raster arithmetic with
        separate Raster/Deform launches, isolating the effect of CTA fusion.
        """
        if torch.is_grad_enabled():
            raise RuntimeError("mixed rendering is inference-only; use torch.no_grad()")
        mode = self.selected_mode if mode is None else mode
        if mode not in ("mixed","serial"):
            raise ValueError("mode must be mixed or serial")
        if self._active:
            raise RuntimeError("one pipeline cannot serve concurrent sequences")
        self._active = True
        try:
            iterator = iter(views)
            current = next(iterator,None)
            if current is None:
                return
            self.prepare_time(current)
            with nvtx_range("mixed/prime"):
                self.prepared.forward_prepared(self.base,self.embeddings,out=self.slots[0])
            slot = 0
            while current is not None:
                following = next(iterator,None)
                raster = self.prepare_raster(current,self.slots[slot])
                image = torch.empty((3,current.image_height,current.image_width),
                                    device=self.embeddings.device,dtype=torch.float32)
                if following is not None:
                    self.prepare_time(following)
                    with nvtx_range("mixed/leaf" if mode == "mixed" else "mixed/serial_leaves"):
                        if mode == "mixed":
                            self.launch_mixed(raster,image,self.slots[1-slot])
                        else:
                            self.backend.raster_render(raster,self.background,image)
                            self.prepared.forward_prepared(self.base,self.embeddings,out=self.slots[1-slot])
                else:
                    with nvtx_range("mixed/drain"):
                        self.backend.raster_render(raster,self.background,image)
                result = dict(render=image,radii=raster[5],visibility_filter=raster[5]>0,
                              depth=None,extras=None,viewspace_points=None)
                if diagnostics:
                    result["deformed"] = self.slots[slot]
                yield result
                current,slot = following,1-slot
        finally:
            self._active = False


def render_sequence(views, pc, pipe, background, iteration, num_down_emb_c=30,
                    num_down_emb_f=30, **kwargs):
    """Create an inference pipeline and yield one result per input camera."""
    pipeline = MixedRenderPipeline(pc,pipe,background,iteration,num_down_emb_c,num_down_emb_f,**kwargs)
    yield from pipeline.render(views)
