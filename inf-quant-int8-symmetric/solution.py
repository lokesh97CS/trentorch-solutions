import numpy as np


def quantize_int8_symmetric(x: np.ndarray) -> dict:
    """
    x: array of any shape, treated as a flat set of values.

    Returns a dict with keys "quantized" (int array), "scale" (float),
    and "dequantized" (float array, same shape as x).
    """
    num_bits=8
    qmax= 2**(num_bits-1)-1
    qmin= -qmax
    x_min = np.nanmin(x)
    x_max = np.nanmax(x)
    x_max = max(abs(x_min),abs(x_max))
    x_min=-x_max
    #f=mx-mp
    scale = (x_max-x_min)/(qmax-qmin)
    quantized_values= np.clip((np.round(x/scale)),qmin,qmax).astype(np.int8)
    dequantized_values= scale*quantized_values
    out={}
    out["quantized"]=quantized_values
    out["scale"]=scale
    out["dequantized"]=dequantized_values
    return out
    
                              
    
                          
    pass
