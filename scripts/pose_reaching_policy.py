"""Goal-conditioned residual policy bootstrapped by the two preserved policies."""
import torch
from tensordict import TensorDict
from rsl_rl.models import MLPModel
from cartesian_tabletop_task import reference_observation

class PoseReachingPolicy(MLPModel):
    def __init__(self,obs,obs_groups,obs_set,output_dim,pickup_checkpoint,grip_checkpoint,**kwargs):
        super().__init__(obs,obs_groups,obs_set,output_dim,**kwargs)
        def frozen(start,end,hidden,path):
            td=TensorDict({'policy':obs['policy'][:,start:end]},batch_size=obs.batch_size)
            model=MLPModel(td,{'actor':['policy']},'actor',12,hidden_dims=hidden,activation='elu',obs_normalization=True,
                distribution_cfg={'class_name':'GaussianDistribution','init_std':.025}).to(obs.device)
            model.load_state_dict(torch.load(path,map_location=obs.device,weights_only=False)['actor_state_dict'])
            model.requires_grad_(False);model.eval();return model
        self.pickup=frozen(0,76,[256,128,64],pickup_checkpoint)
        self.grip=frozen(76,132,[128,128,64],grip_checkpoint)
        last=[m for m in self.mlp.modules() if isinstance(m,torch.nn.Linear)][-1]
        torch.nn.init.zeros_(last.weight);torch.nn.init.zeros_(last.bias)
        self.register_buffer('pickup_scale',torch.tensor([.015]*3+[.01]*3+[.04]*6))

    def forward(self,obs,masks=None,hidden_state=None,stochastic_output=False):
        x=obs['policy']
        with torch.no_grad():
            pickup=self.pickup(TensorDict({'policy':reference_observation(x[:,:76])},batch_size=obs.batch_size))
            grip_input=x[:,76:132].clone()
            # The old grip prior only saw small translation goals. The new
            # residual receives the complete, unclipped goal error in x.
            grip_input[:,39:42].clamp_(-.03,.03)
            grip=self.grip(TensorDict({'policy':grip_input},batch_size=obs.batch_size))
        residual=torch.tanh(self.mlp(self.get_latent(obs,masks,hidden_state)))
        initial=pickup+self.pickup_scale*residual
        moving=torch.cat((.35*residual[:,:6],grip[:,6:]+.5*residual[:,6:]),-1)
        mean=torch.where((x[:,138]>.5)[:,None],initial,moving)
        if self.distribution is not None and stochastic_output:
            self.distribution.update(mean);return self.distribution.sample()
        return mean

    def as_jit(self):raise NotImplementedError('Use native checkpoint playback for the composite pose policy.')
    def as_onnx(self,*args,**kwargs):raise NotImplementedError('Use native checkpoint playback for the composite pose policy.')
