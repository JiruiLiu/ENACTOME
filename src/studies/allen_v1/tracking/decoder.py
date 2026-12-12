"""Five-action tracking from the current neural position estimate."""
import numpy as np

def select_action(position, cursor):
    alternatives=np.clip(cursor+np.array([[0,0],[-6,0],[6,0],[0,-6],[0,6]],np.float32),np.array([0,0],np.float32),np.array([119,239],np.float32))
    action=np.square(alternatives-np.clip(position,np.array([0,0],np.float32),np.array([119,239],np.float32))).sum(-1).argmin()
    return int(action),alternatives[action]

def track(positions, targets):
    cursors=np.broadcast_to(np.array([59.5,119.5],np.float32),(len(positions),2)).copy()
    history=[cursors.copy()];actions=[]
    for step in range(positions.shape[1]):
        result=[select_action(p,c) for p,c in zip(positions[:,step],cursors)]
        actions.append([r[0] for r in result]);cursors=np.stack([r[1] for r in result]);history.append(cursors.copy())
    history=np.stack(history,axis=1);distance=np.linalg.norm(history[:,1:]-targets,axis=-1)
    return dict(mean_error_px=float(distance.mean()),within20=float((distance<=20).mean()),
                per_trajectory_error_px=distance.mean(1).tolist()),dict(cursor_positions_yx=history,
                target_positions_yx=targets,distances_px=distance,actions=np.array(actions).T)
