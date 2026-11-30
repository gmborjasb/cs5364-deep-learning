# CS5364 - Deep Learning

Repositorio con implementaciones en **PyTorch** de arquitecturas y algoritmos de Deep Learning, organizados por semana/tema para estudio, referencia y práctica.

---

## Estructura del Proyecto

```text
.
├── pyproject.toml              # Dependencias y configuración del proyecto (uv / Python >= 3.13)
├── README.md
├── docs/                       # Material teórico, asesorías y banco de ejercicios
└── src/
    └── deep/
        ├── models/             # Implementaciones limpias y modulares (wk03_... a wk15_...)
        └── labs/               # Scripts de laboratorio por sesión (session1_1_... a session12_0_...)
```

---

## Detalle del Código — `src/deep/models/`

Cada archivo en `src/deep/models/` sigue la nomenclatura `wkXX_<tema>.py`, documenta las **dimensiones de tensores** paso a paso (en CNNs, RNNs y bloques de atención) y encapsula los pasos de entrenamiento en funciones compactas y reutilizables.

### 1. Secuencias, Transformers y Atención Visual

| Archivo | Arquitectura / Tema | Componentes principales | Dimensiones clave |
| :--- | :--- | :--- | :--- |
| [`wk03_lstm.py`](src/deep/models/wk03_lstm.py) | RNNs, LSTM y GRU desde cero | `LSTMCell`, `PeepholeLSTM`, `GRUCell`, `MultiLayerLSTM`, `LSTMManyToOne`, `LSTMOneToMany`, `LSTMManyToMany`, `SeqToSeq` | `[B, T, D_in]` → `[B, T, D_out]` |
| [`wk04_transformer.py`](src/deep/models/wk04_transformer.py) | Transformer (Self & Cross Attention) | `MultiHeadAttention`, `TransformerEncoderBlock`, `TransformerDecoderBlock`, `make_causal_mask` | `[B, L, D]` → `[B, H, L, d_k]` → `[B, H, L, L]` |
| [`wk05_cbam.py`](src/deep/models/wk05_cbam.py) | CBAM (Atención de Canal + Espacial) | `ChannelAttention`, `SpatialAttention`, `CBAM` | `[B, C, H, W]` × `[B, C, 1, 1]` × `[B, 1, H, W]` |
| [`wk05_levit.py`](src/deep/models/wk05_levit.py) | LeViT (Vision Transformer híbrido) | `ConvPatchEmbedding`, `AttentionHeads`, `RegAttentionBlock`, `DownAttentionBlock`, `LeViT` | `[B, 3, 224, 224]` → `14×14` → `7×7` → `4×4` → `[B, K]` |
| [`wk05_detr.py`](src/deep/models/wk05_detr.py) | DETR (Detección End-to-End) | `DETREncoderLayer`, `DETRDecoderLayer`, `DETR` | `[B, C, H, W]` → `[B, H*W, D]` → cajas `[B, N_q, 4]` + clases `[B, N_q, C+1]` |

### 2. Segmentación Semántica y Detección

| Archivo | Arquitectura / Tema | Componentes principales | Dimensiones clave |
| :--- | :--- | :--- | :--- |
| [`wk06_deeplabv3.py`](src/deep/models/wk06_deeplabv3.py) | DeepLabV3+ (ASPP + Decoder) | `ASPP` (5 ramas: `1×1`, dilatadas `6/12/18`, image pooling), `DeepLabEncoder`, `DeepLabDecoder`, `DeepLabV3Plus` | `[B, 3, H, W]` → `H/16` + `H/4` → `[B, num_classes, H, W]` |
| [`wk06_yolo26.py`](src/deep/models/wk06_yolo26.py) | Bloques YOLO modernos + PSA | `Conv`, `Bottleneck`, `C3K`, `C3K2`, `SPPF`, `Attention`, `PSABlock` | `[B, C, H, W]` (con atención global + rama local 3×3) |

### 3. Teacher-Student y Aprendizaje Autosupervisado (SSL)

| Archivo | Arquitectura / Tema | Componentes principales | Qué implementa |
| :--- | :--- | :--- | :--- |
| [`wk10_teacher_student.py`](src/deep/models/wk10_teacher_student.py) | Paradigmas Teacher-Student | `distillation_loss`, `deit_loss`, `byol_loss`, `dino_loss`, `sinkhorn_knopp`, `ibot_patch_loss`, `koleo_regularizer`, `dinov2_loss`, `momentum_update` | KD clásica, DeiT, BYOL simétrico, DINO multi-crop y DINOv2 |
| [`wk10_ibot.py`](src/deep/models/wk10_ibot.py) | iBOT (Online Tokenizer + MIM) | `sample_patch_mask`, `iBOTHead`, `momentum_update`, `update_centers`, `ibot_loss`, `train_ibot_step` | Destilación global `[CLS]` + predicción de parches enmascarados con EMA |
| [`wk14_vicreg.py`](src/deep/models/wk14_vicreg.py) | VICReg (SSL sin negativos) | `invariance_loss`, `variance_loss`, `covariance_loss`, `vicreg_loss`, `train_vicreg_step` | Regularización de Invarianza, Varianza y Covarianza sobre `[B, D]` |
| [`wk15_clip.py`](src/deep/models/wk15_clip.py) | CLIP (Contrastive Image-Text) | `clip_loss`, `train_clip_step` | Alineación multimodal con matriz de similitud `[B, B]` y `log_tau` entrenable |
| [`wk15_dkd.py`](src/deep/models/wk15_dkd.py) | DKD (Decoupled KD) | `dkd_loss`, `train_dkd_step` | Descomposición de KL en `TCKD` (`[B, 2]`) y `NCKD` (clases no objetivo) |

### 4. Modelos Generativos (GANs, Difusión, Flow Matching y VAE)

| Archivo | Arquitectura / Tema | Componentes principales | Qué implementa |
| :--- | :--- | :--- | :--- |
| [`wk11_gan.py`](src/deep/models/wk11_gan.py) | DCGAN + 4 variantes GAN | `Generator`, `Discriminator`, `gradient_penalty`, `train_vanilla_gan_step`, `train_wgan_step`, `train_wgan_gp_step`, `train_sngan_step` | Fases separadas de Discriminador/Crítico y Generador (BCE, Wasserstein, GP, Hinge + Spectral Norm) |
| [`wk11_style_gan.py`](src/deep/models/wk11_style_gan.py) | StyleGAN y StyleGAN2 | `MappingNetwork`, `AdaIN`, `SynthesisBlock`, `StyleGANGenerator`, `StyleGANDiscriminator`, `train_stylegan_step`, `ModDemodConv2d`, `path_length_penalty` | Espacio de estilo $W$, inyección de ruido, penalización R1, modulación/demodulación y Path Length |
| [`wk12_diffusion_models.py`](src/deep/models/wk12_diffusion_models.py) | Difusión (DDPM y DDIM) | `DDPMScheduler`, `train_ddpm_step`, `generate_ddpm`, `generate_ddim` | Proceso forward $q(x_t \mid x_0)$, entrenamiento por predicción de ruido y muestreo estocástico/determinista |
| [`wk13_flow_matching.py`](src/deep/models/wk13_flow_matching.py) | Flow Matching (OT-CFM y Rectified Flow) | `ot_psi_t`, `ot_u_target`, `train_ot_cfm_step`, `rectified_psi_t`, `rectified_u_target`, `train_rectified_flow_step`, `sample_rk4`, `sample_ode_int` | Entrenamiento de campos vectoriales $v_\theta(x_t, t)$ e integración ODE (RK4 manual y `torchdiffeq`) |
| [`wk14_r3gan.py`](src/deep/models/wk14_r3gan.py) | R3GAN (Relativistic + R1/R2) | `train_r3gan_step` | Pérdida relativista $r = D(\text{real}) - D(\text{fake})$ con penalizaciones de gradiente R1 y R2 |
| [`wk15_vae.py`](src/deep/models/wk15_vae.py) | Variational Autoencoder (VAE) | `VAE`, `vae_loss`, `train_vae_step` | Encoder, *reparameterization trick*, Decoder y pérdida $-\text{ELBO} = \text{MSE} + \beta D_{KL}$ |

---

## Detalle del Código — `src/deep/labs/`

Scripts prácticos desarrollados por sesión del curso:

| Sesión | Archivo(s) | Tema |
| :--- | :--- | :--- |
| 1.1 | `session1_1_mlp.py` | Perceptrón Multicapa (MLP) |
| 2.0 | `session2_0_lenet.py` | CNN clásica (LeNet) |
| 3.0 – 3.1 | `session3_0_vgg.py`, `session3_0_resnet.py`, `session3_0_efficientnet.py`, `session3_1_lstm.py` | CNNs modernas (VGG, ResNet, EfficientNet) y LSTM |
| 4.0 | `session4_0_transformers.py` | Self-Attention y Transformers |
| 6.0 | `session6_0_unet.py` | Segmentación con U-Net |
| 7.0 – 7.1 | `session7_0_contrastive_learning.py`, `session7_0_clip.py`, `session7_1_masking.py` | Aprendizaje contrastivo, CLIP y Masking |
| 9.0 – 9.1 | `session9_0_teacher_student.py`, `session9_1_jepa.py` | Teacher-Student y JEPA |
| 10.2 | `session10_2_gan.py`, `session10_2_stylegan2.py` | GANs y StyleGAN2 |
| 11.0 – 12.0 | `session11_0_diffusion_models.py`, `session12_0_flow_matching.py` | Modelos de Difusión y Flow Matching |

---

## Convenciones de Notación en Comentarios

Para facilitar la lectura de los `forward` y bucles de entrenamiento, todos los módulos usan la siguiente notación de dimensiones:

- `B`: tamaño de batch (`batch_size`)
- `C`: número de canales (en CNNs)
- `H, W`: alto y ancho espacial de mapas de características
- `T, L, L_q, L_k`: longitud de secuencia / número de tokens
- `D` (`d_model`): dimensión de embedding
- `H_heads` (`n_heads`), `d_k`, `d_v`: número de cabezas de atención y dimensión por cabeza
