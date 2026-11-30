"""A zero-initialized grip correction around the actual pickup joint targets."""
import torch
from tensordict import TensorDict
from pose_reaching_policy import PoseReachingPolicy
from cartesian_tabletop_task import reference_observation

class GripRetentionPolicy(PoseReachingPolicy):
    def forward(self,obs,masks=None,hidden_state=None,stochastic_output=False):
        x=obs['policy']
        with torch.no_grad():
            pickup=self.pickup(TensorDict({'policy':reference_observation(x[:,:76])},batch_size=obs.batch_size))
        correction=torch.tanh(self.mlp(self.get_latent(obs,masks,hidden_state)))
        # No legacy grip-policy offset is added at handoff. Zero means retain
        # exactly the finger targets that produced the real successful pickup.
        moving=torch.cat((.15*correction[:,:6],.1*correction[:,6:]),-1)
        mean=torch.where((x[:,138]>.5)[:,None],pickup,moving)
        if self.distribution is not None and stochastic_output:
            self.distribution.update(mean)
            sampled=self.distribution.sample()
            # Pickup is frozen in training as well as evaluation. Its actions
            # must not acquire exploration noise while learning retention.
            return torch.where((x[:,138]>.5)[:,None],pickup,sampled)
        return mean
