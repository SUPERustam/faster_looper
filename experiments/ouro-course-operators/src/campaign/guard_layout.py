"""Map the adaptive decoder's strided score slices without materializing them."""
from math import prod


def guard_layout(shape, strides):
    if len(shape) not in (2, 3, 4) or len(shape) != len(strides) or not all(n > 0 for n in shape):
        raise ValueError(f"Unexpected score shape {shape}")
    contiguous = 1
    for size, stride in zip(reversed(shape[1:]), reversed(strides[1:]), strict=True):
        if stride != contiguous:
            raise ValueError(f"Expected contiguous scores within each group: {strides}")
        contiguous *= size
    if strides[0] < contiguous:
        raise ValueError(f"Score groups overlap: {strides}")
    return prod(shape), contiguous, strides[0]
