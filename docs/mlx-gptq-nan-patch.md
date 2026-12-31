# MLX GPTQ FP32 Hessian Patch (`mlx-lm 0.32.2`)

Cast `xf` to `mx.float32` before accumulating `xf.T @ xf` in `mlx_lm/quant/gptq.py` (line 47) to prevent BF16/FP16 overflow and NaN/Inf scale corruption under `batch_size=8` calibration:

```diff
--- a/mlx_lm/quant/gptq.py
+++ b/mlx_lm/quant/gptq.py
@@ -44,7 +44,7 @@
         self.H = mx.array(0.0)
 
     def __call__(self, x, *args, **kwargs):
-        xf = x.flatten(0, -2)
+        xf = x.flatten(0, -2).astype(mx.float32)
         self.H = self.H + xf.T @ xf
         return self.module(x, *args, **kwargs)
```
