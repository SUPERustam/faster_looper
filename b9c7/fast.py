from wave import *
import ctypes
lib=ctypes.CDLL('/tmp/b9c7/'+out.name+'.so')
lib.rms.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]*2+[ctypes.c_void_p]
def rms(x,w,width):
    assert x.is_contiguous() and x.dtype==torch.bfloat16 and x.shape[-1]==2048
    y=torch.empty_like(x)
    assert lib.rms(x.data_ptr(),w.data_ptr(),y.data_ptr(),x.numel()//2048,width,torch.cuda.current_stream().cuda_stream)==0
    return y
class Fast(Wave):
    sparse=True
    def norm(self,module,x):
        return rms(x,module.weight,256 if self.b==1 else 128)
