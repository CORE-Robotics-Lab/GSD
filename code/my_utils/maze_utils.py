
import torch

def heat_fn_arc(arr_inp, radius=1.0, strength=5.0):
    arr = arr_inp[:, :2]
    norms = torch.linalg.norm(arr, dim=1, keepdim=True) + 1e-8
    distfrom2circle = torch.linalg.norm(arr - radius*arr/norms, dim=1)
    inq1 = torch.logical_and(arr[:, 0] > 0, arr[:, 1] > 0)
    heat = torch.exp(-distfrom2circle*strength)
    heat[torch.logical_not(inq1)] = 0
    return heat
