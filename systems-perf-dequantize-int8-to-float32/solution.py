
import numpy as np

from _load import load_solution

quantize = load_solution("systems-perf-quantize-float32-to-int8").quantize


def dequantize(q: np.ndarray, scale: float, zero_point: int) -> np.ndarray:
    """
    q: int8 array (or any integer array), the output of quantize()
    scale, zero_point: the exact values quantize() returned alongside q

    Inverts quantize()'s forward mapping: integer units back to float
    units. Never perfectly recovers the original values (that data was
    permanently lost when quantize() rounded to the nearest integer),
    but should be very close.
    """
    #f=mq-mp
    #f=m(q-p)
    dequantize_values= scale*(q.astype(np.int32)-zero_point)
    return dequantize_values
    
    pass


def quantization_error(x: np.ndarray, q: np.ndarray, scale: float, zero_point: int) -> float:
    """
    x: the original float array quantize() was called on
    q, scale, zero_point: quantize(x)'s own output

    Returns the maximum absolute difference between the original values
    and what dequantizing q reconstructs -- how much information
    quantization actually lost, in the original float units.
    """
    dq= dequantize(q,scale,zero_point)
    error = float(np.max(np.abs(x-dq)))
    return error
    pass
