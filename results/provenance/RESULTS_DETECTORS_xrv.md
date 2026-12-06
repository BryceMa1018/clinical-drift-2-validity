# Detector comparison — TAE vs BBSD vs TAE+BBSD (xrv)

10 windows x 300 images, drift injected from window 6. Reference = 1,500 control samples. alpha = 0.05.

| method | level | features | discrete MMD² | p | SPC alarm | delay | false alarm before onset |
|---|---|---|---|---|---|---|---|
| TAE (image) | strong | 512 | 0.0146 | 0.002 | 6 | 0 | no |
| TAE (image) | mild | 512 | 0.0015 | 0.002 | 6 | 0 | no |
| BBSD (output) | strong | 14 | 0.0119 | 0.002 | 6 | 0 | no |
| BBSD (output) | mild | 14 | 0.0005 | 0.066 | 7 | 1 | no |
| TAE+BBSD | strong | 526 | 0.0145 | 0.002 | 6 | 0 | no |
| TAE+BBSD | mild | 526 | 0.0015 | 0.002 | 6 | 0 | no |

Null stream (no drift) SPC alarms: TAE (image)=None, BBSD (output)=None, TAE+BBSD=None

Balanced concatenation (each block / sqrt(dim)) on the strong drift: MMD²=0.0121, p=0.002, alarm=6.
