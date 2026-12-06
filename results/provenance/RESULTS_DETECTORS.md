# Detector comparison — TAE vs BBSD vs TAE+BBSD

10 windows x 300 images, drift injected from window 6. Reference = 1,500 control samples. alpha = 0.05.

| method | level | features | discrete MMD² | p | SPC alarm | delay | false alarm before onset |
|---|---|---|---|---|---|---|---|
| TAE (image) | strong | 256 | 0.0156 | 0.002 | 6 | 0 | no |
| TAE (image) | mild | 256 | 0.0011 | 0.002 | 6 | 0 | no |
| BBSD (output) | strong | 14 | 0.0147 | 0.002 | 6 | 0 | no |
| BBSD (output) | mild | 14 | 0.0008 | 0.034 | 7 | 1 | no |
| TAE+BBSD | strong | 270 | 0.0192 | 0.002 | 6 | 0 | no |
| TAE+BBSD | mild | 270 | 0.0014 | 0.002 | 6 | 0 | no |

Null stream (no drift) SPC alarms: TAE (image)=None, BBSD (output)=None, TAE+BBSD=None

Balanced concatenation (each block / sqrt(dim)) on the strong drift: MMD²=0.0155, p=0.002, alarm=6.
