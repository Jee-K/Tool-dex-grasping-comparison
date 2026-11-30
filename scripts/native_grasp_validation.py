"""Select a retained grasp whose recorded robot geometry is clear."""
import numpy as np
from robot_collision import RobotCollisionChecker


def select_clear_grasp(report):
    checker=RobotCollisionChecker(conservative_visual=True)
    order=np.argsort(-np.array(report['longest_retention_s']),kind='stable')
    rejected=[]
    for candidate in order:
        if report['longest_retention_s'][candidate]<1.:break
        collisions=[]
        for frame in report['records']:
            result=checker.check(report['physical_joint_names'],frame['joint_positions'][candidate])
            if result:collisions.append({'step':frame['step'],'collisions':result})
        if collisions:
            rejected.append({'candidate':int(candidate),'first_collision':collisions[0]})
            continue
        grid=[(curl,cmc,thumb) for curl in (.8,1.,1.2,1.35) for cmc in (-1.1,-1.4,-1.7,-1.95) for thumb in (.35,.65,1.,1.3)]
        curl,cmc,thumb=grid[int(candidate)%len(grid)]
        report['best_candidate']=int(candidate)
        report['best_hand_commands_rad']={**{f+'_mcp':curl for f in ('index','middle','ring','pinky')},'thumb_mcp':thumb,'thumb_cmc':cmc}
        report['best_robot_geometry_collisions']=[]
        report['rejected_retained_candidates']=rejected
        report['success']=bool(report['open_hand_control_passed'])
        return report
    report['success']=False
    report['rejected_retained_candidates']=rejected
    return report
