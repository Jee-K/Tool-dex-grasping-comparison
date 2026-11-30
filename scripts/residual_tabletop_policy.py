"""Bounded learned feedback around a frozen, learned reference-motion prior."""
from pathlib import Path
import torch
from tensordict import TensorDict
from rsl_rl.models import MLPModel
from cartesian_tabletop_task import reference_observation

class ResidualCartesianModel(MLPModel):
    def __init__(self,obs,obs_groups,obs_set,output_dim,reference_checkpoint,**kwargs):
        super().__init__(obs,obs_groups,obs_set,output_dim,**kwargs)
        self.reference_model=MLPModel(obs,obs_groups,obs_set,output_dim,**kwargs)
        path=Path(reference_checkpoint)
        self.reference_model.load_state_dict(torch.load(path,map_location=obs.device,weights_only=False)['actor_state_dict'])
        self.reference_model.requires_grad_(False)
        last=[m for m in self.mlp.modules() if isinstance(m,torch.nn.Linear)][-1]
        torch.nn.init.zeros_(last.weight);torch.nn.init.zeros_(last.bias)
        self.register_buffer('residual_scale',torch.tensor([.05]*3+[.025]*3+[.05]*6))

    def forward(self,obs,masks=None,hidden_state=None,stochastic_output=False):
        # The prior gets reset/goal/clock context. The residual sees full state.
        with torch.no_grad():
            prior_obs=TensorDict({'policy':reference_observation(obs['policy'])},batch_size=obs.batch_size)
            prior=self.reference_model(prior_obs)
        correction=self.residual_scale*torch.tanh(self.mlp(self.get_latent(obs,masks,hidden_state)))
        mean=prior+correction
        if self.distribution is not None and stochastic_output:
            self.distribution.update(mean);return self.distribution.sample()
        return mean

    def as_jit(self):raise NotImplementedError('Residual policy JIT export is not implemented; use native checkpoint playback.')
    def as_onnx(self,*args,**kwargs):raise NotImplementedError('Residual policy ONNX export is not implemented; use native checkpoint playback.')
