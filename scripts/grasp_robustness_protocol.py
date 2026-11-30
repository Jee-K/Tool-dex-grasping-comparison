"""Fixed, training-free load screen for previously retained grasp states."""
METHODS={'DexGraspNet':('dexgraspnet','benchmark-v1'),
         'GenDexGrasp':('gendexgrasp','benchmark-v2'),
         'DRO-Grasp':('dro-grasp','benchmark-v1'),
         'GraspIt':('graspit','benchmark-v1')}

def conditions():
    rows=[]
    # Normal downward gravity is the restoration/control condition.
    axes=[('nz',[0,0,-1]),('pz',[0,0,1]),('px',[1,0,0]),
          ('nx',[-1,0,0]),('py',[0,1,0]),('ny',[0,-1,0])]
    for group in ('gravity','pull','twist'):
        for label,axis in axes:rows.append(dict(name=group+'_'+label,group=group,axis=axis))
    return rows

def wrench(condition,mass):
    axis=condition['axis'];force=[0.,0.,0.];torque=force.copy()
    if condition['group']=='gravity':
        force=[mass*9.81*x for x in axis];force[2]+=mass*9.81
    elif condition['group']=='pull':force=[5.*x for x in axis]
    else:torque=[.1*x for x in axis]
    return force,torque

PROTOCOL=dict(conditions=conditions(),settle_seconds=2.,ramp_seconds=1.,peak_hold_seconds=10.,
    pull_newtons=5.,torque_nm=.1,slip_m=.01,rotation_slip_degrees=15.,
    minimum_contact_fraction=.9,final_stable_seconds=1.,maximum_relative_linear_speed_m_s=.05,
    maximum_relative_angular_speed_rad_s=.5,table_clearance_m=.02,
    initialization='Fresh clone of the final recorded retained state for EVERY condition; zero velocities',
    control='Original fixed arm/finger PD targets, preload, effort limits and coupling; no retraining or adaptation',
    gravity_test='Tool-only world-frame force m*(desired_gravity - world_gravity); robot gravity unchanged; not physical wrist rotation',
    load_application='World-frame force/torque at object COM; one-second linear ramp, ten-second peak',
    failure='Slip/rotation/table-clearance failure latched; external load removed afterward; no teleport or recovery credit',
    score='Secure-screen survivor must pass all18 independent conditions, including normal-gravity restoration control',
    eligibility='Only prior airborne-retained candidates can qualify; original failures remain in all-selected denominator',
    native_policy='DexGrasp-Zero had no successful pickups; no acquired grasps eligible for robustness testing',
    limitation='Finite directional/load screen, not proof of force closure or functional tool-use readiness')
