| model               | params | GMACs@720p (learned convs) | CPU ms@720p (end-to-end, 4T, median) | BSDS100 PSNR/SSIM | Set14 PSNR/SSIM | Set5 PSNR/SSIM | manga109 PSNR/SSIM | urban100 PSNR/SSIM | avg PSNR | avg SSIM |
|---------------------|--------|----------------------------|--------------------------------------|-------------------|-----------------|----------------|--------------------|--------------------|----------|----------|
| bicubic             | 0      | 0.000                      | 15                                   | 26.05 / 0.6721    | 26.22 / 0.7088  | 28.63 / 0.8137 | 25.07 / 0.7904     | 23.24 / 0.6615     | 25.84    | 0.7293   |
| fsrcnn_x4           | 24,683 | 1.402                      | 36                                   | 26.83 / 0.7103    | 27.44 / 0.7521  | 30.33 / 0.8614 | 27.08 / 0.8475     | 24.29 / 0.7168     | 27.19    | 0.7776   |
| espcn_x4_bs8_e70    | 37,200 | 2.134                      | 20                                   | 26.87 / 0.7111    | 27.50 / 0.7538  | 30.46 / 0.8638 | 27.34 / 0.8530     | 24.37 / 0.7197     | 27.31    | 0.7803   |
| efficient2_c40b5_x4 | 40,248 | 2.267                      | 93                                   | 27.12 / 0.7207    | 27.93 / 0.7651  | 31.11 / 0.8781 | 28.51 / 0.8772     | 24.90 / 0.7428     | 27.91    | 0.7968   |

Note: GMACs count only the learned conv / transposed-conv layers. The bicubic skip (and the bicubic baseline's interpolation) is NOT counted in GMACs, but IS included in the end-to-end CPU runtime, so runtime can differ between models with equal GMACs.
