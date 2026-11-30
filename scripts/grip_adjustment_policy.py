"""Frozen pickup followed by learned wrist corrections and hand velocities."""
import torch
from tensordict import TensorDict
from pose_reaching_policy import PoseReachingPolicy
from cartesian_tabletop_task import reference_observation

class GripAdjustmentPolicy(PoseReachingPolicy):
    def forward(self,obs,masks=None,hidden_state=None,stochastic_output=False):
        x=obs['policy'];pickup_phase=(x[:,138]>.5)[:,None]
        with torch.no_grad():
            pickup=self.pickup(TensorDict({'policy':reference_observation(x[:,:76])},batch_size=obs.batch_size))
        correction=torch.tanh(self.mlp(self.get_latent(obs,masks,hidden_state)))
        # Static load testing must measure grip resistance, so its arm is held.
        wrist=torch.where((x[:,139]>.5)[:,None],correction[:,:6],.15*correction[:,:6])
        wrist=wrist*(x[:,140]<.5)[:,None]
        moving=torch.cat((wrist,correction[:,6:]),-1)
        mean=torch.where(pickup_phase,pickup,moving)
        if self.distribution is not None and stochastic_output:
            self.distribution.update(mean)
            return torch.where(pickup_phase,pickup,self.distribution.sample())
        return mean
