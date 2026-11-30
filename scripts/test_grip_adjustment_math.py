"""Check the test loads against independent expected ramp/rotation values."""
import math
import torch
from grip_adjustment_math import test_load_wrench

def test_loads():
    t=torch.tensor([0.,1.,2.,3.,4.],dtype=torch.float64)
    f,tau=test_load_wrench(t,2.,.04)
    torch.testing.assert_close(f[0],torch.zeros(3,dtype=t.dtype))
    torch.testing.assert_close(tau[0],torch.zeros(3,dtype=t.dtype))
    torch.testing.assert_close(f[1],torch.tensor([0.,1.,-.5],dtype=t.dtype),atol=1e-12,rtol=0)
    torch.testing.assert_close(f[2],torch.tensor([-2.,0.,-1.],dtype=t.dtype),atol=1e-12,rtol=0)
    assert bool((f[:,2]<=0).all()),'Load must never lift/support the tool'
    assert float(tau.abs().max())<=.04+1e-12
    f,tau=test_load_wrench(t,0.,0.)
    assert not bool(f.any()) and not bool(tau.any())

if __name__=='__main__':test_loads();print('Ramped load magnitude/direction checks passed')
