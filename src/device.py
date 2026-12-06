
import torch


def pick_device():
    #NVIDIA GPU if present, 
    #otherwise Apple GPU, 
    #otherwise CPU.
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_name(device):
   #Print device name
    if device.type == "cuda":
        return torch.cuda.get_device_name(0)
    return {"mps": "Apple GPU (MPS)", "cpu": "CPU"}[device.type]


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
