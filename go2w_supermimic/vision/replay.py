"""Vision replay with privileged randomized dynamics and compressed camera state."""
import torch
from go2w_supermimic.core.replay import Replay as BaseReplay
from .camera import PARAM_DIM,POSE_HISTORY
from .config import DepthConfig, VISION_KINDS
from .climb import CLIMB_PROGRESS_DIM
from .rewards import straight_traversal

class Replay(BaseReplay):
  priority_course_types = (1, VISION_KINDS.index("platform"), VISION_KINDS.index("platform_down"))

  def __init__(self,*args,context_dim=7,**kwargs):
    super().__init__(*args,**kwargs)
    base=self.data['context']; t,n=base.shape[:2]
    self.data['context']=torch.zeros(t,n,context_dim,device=base.device)
    self.data['climb_best'] = torch.zeros(t, n, CLIMB_PROGRESS_DIM, device=base.device)
    self.data['climb_approach'] = torch.zeros(t, n, 1, device=base.device, dtype=torch.bool)
    c=DepthConfig()
    for key,size in [('camera_params',PARAM_DIM),('camera_fifo',POSE_HISTORY*12),('camera_clock',1),('camera_image',c.width*c.height)]:
      self.data[key]=torch.zeros(t,n,size,device=base.device,dtype=torch.uint8 if key=='camera_image' else torch.float32)


  def sample_imagination(self, batch):
    """Reserve up to a quarter of seeds for measured pre-contact approaches."""
    reserve = batch // 4
    if not reserve:
      return {k: v[:, 0] for k, v in self.sample(batch, 1).items()}, 0
    count = self.data['state'].shape[1]
    candidates = torch.randint(self.size * count, (reserve * 32,), device=self.data['state'].device)
    times, envs = candidates.div(count, rounding_mode='floor'), candidates.remainder(count)
    approach = self.data['climb_approach'][times, envs, 0]
    valid = self.data['valid'][times, envs, 0].bool()
    straight = straight_traversal(self.data['command'][times, envs])
    selected = candidates[approach & valid & straight].unique()
    selected = selected[torch.randperm(len(selected), device=selected.device)[:reserve]]
    targeted = selected.numel()
    uniform = torch.randint(self.size * count, (batch - targeted,), device=selected.device)
    indices = torch.cat((selected, uniform))
    times, envs = indices.div(count, rounding_mode='floor'), indices.remainder(count)
    return {k: v[times, envs] for k, v in self.data.items()}, targeted
