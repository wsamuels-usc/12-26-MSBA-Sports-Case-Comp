"""Player/lineup style profiles from shot zones: what a lineup attacks (rim/mid/three) and what it allows."""
import numpy as np, pickle

def player_profiles(shots, npl):
    """share_off[p,z]: zone mix of his team's shots while he is on the floor; share_def[p,z]: zone mix of shots his opponents take."""
    z = shots['zone']; offh = shots['off_home'].astype(bool)
    offL = np.where(offh[:, None], shots['H'], shots['A']); defL = np.where(offh[:, None], shots['A'], shots['H'])
    att_off = np.zeros((npl, 3)); att_def = np.zeros((npl, 3))
    for k in range(5):
        np.add.at(att_off, (offL[:, k], z), 1); np.add.at(att_def, (defL[:, k], z), 1)
    so = (att_off + 1) / (att_off.sum(1, keepdims=True) + 3); sd = (att_def + 1) / (att_def.sum(1, keepdims=True) + 3)
    return so, sd            # each row sums to 1 over (rim, mid, three)

def lineup_style(share, idx):    # idx: (n,5) player codes -> (n,3) mean zone mix
    return share[idx].mean(1)
