# Results and Models

Below, we provide the results for different network settings and datasets.

**NOTE:** The results for the models' throughput and number of operations are averaged across the validation set using a batch size of 1.

## ADE20K

We provide the evaluation results and the checkpoints of Segmenter models with Mask Transformer decoder, that have been trained with G2TM applied at the 2nd (@2) layer with a varying threshold (curriculum) whose final value is 0.88.

<table>
    <tr>
        <th>Backbone</th>
        <th>Crop size</th>
        <th>mIoU</th>
        <th>Im/sec</th>
        <th>GFLOPs</th>
        <th colspan="3">Download</th>
    </tr>
    <tr>
        <td>ViT-Ti/16</td>
        <td>512x512</td>
        <td>40.1</td>
        <td>147.4</td>
        <td>12.8</td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/ade20k/mask_transformer/T/segm_T/best_checkpoint_40.65.pth?download=true">model</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/ade20k/mask_transformer/T/segm_T/variant.yml?download=true">config</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/ade20k/mask_transformer/T/segm_T/log.txt?download=true">log</a></td>
    </tr>
    <tr>
        <td>ViT-Ti/16 + G2TM@2 </td>
        <td>512x512</td>
        <td>39.9</td>
        <td>136.5</td>
        <td>7.8</td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/ade20k/mask_transformer/T/g2tm_segm_T_L2_T0.88/best_checkpoint_39.94.pth?download=true">model</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/ade20k/mask_transformer/T/g2tm_segm_T_L2_T0.88/variant.yml?download=true">config</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/ade20k/mask_transformer/T/g2tm_segm_T_L2_T0.88/log.txt?download=true">log</a></td>
    </tr>
    <tr>
        <td>ViT-S/16</td>
        <td>512x512</td>
        <td>46.5</td>
        <td>94.9</td>
        <td>38.6</td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/ade20k/mask_transformer/S/segm_S/best_checkpoint_46.48.pth?download=true">model</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/ade20k/mask_transformer/S/segm_S/variant.yml?download=true">config</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/ade20k/mask_transformer/S/segm_S/log.txt?download=true">log</a></td>
    </tr>
    <tr>
        <td>ViT-S/16 + G2TM@2</td>
        <td>512x512</td>
        <td>46.6</td>
        <td>105.5</td>
        <td>26.1</td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/ade20k/mask_transformer/S/g2tm_segm_S_L2_T0.88/best_checkpoint_46.56.pth?download=true">model</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/ade20k/mask_transformer/S/g2tm_segm_S_L2_T0.88/variant.yml?download=true">config</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/ade20k/mask_transformer/S/g2tm_segm_S_L2_T0.88/log.txt?download=true">log</a></td>
    </tr>
    <tr>
        <td>ViT-B/16</td>
        <td>512x512</td>
        <td>49.6</td>
        <td>43.2</td>
        <td>129.6</td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/ade20k/mask_transformer/B/segm_B/best_checkpoint_49.55.pth?download=true">model</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/ade20k/mask_transformer/B/segm_B/variant.yml?download=true">config</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/ade20k/mask_transformer/B/segm_B/log.txt?download=true">log</a></td>
    </tr>
    <tr>
        <td>ViT-B/16 + G2TM@2 </td>
        <td>512x512</td>
        <td>48.1</td>
        <td>57.9</td>
        <td>82.5</td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/ade20k/mask_transformer/B/g2tm_segm_B_L2_T0.88/best_checkpoint_48.73.pth?download=true">model</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/ade20k/mask_transformer/B/g2tm_segm_B_L2_T0.88/variant.yml?download=true">config</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/ade20k/mask_transformer/B/g2tm_segm_B_L2_T0.88/log.txt?download=true">log</a></td>
    </tr>
    <tr>
        <td>ViT-L/16</td>
        <td>512x512</td>
        <td>52.3</td>
        <td>15</td>
        <td>400.1</td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/ade20k/mask_transformer/L/segm_L/best_checkpoint_52.29.pth?download=true">model</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/ade20k/mask_transformer/L/segm_L/variant.yml?download=true">config</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/ade20k/mask_transformer/L/segm_L/log.txt?download=true">log</a></td>
    </tr>
    <tr>
        <td>ViT-L/16 + G2TM@2 </td>
        <td>512x512</td>
        <td>50.2</td>
        <td>26</td>
        <td>211</td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/ade20k/mask_transformer/L/g2tm_segm_L_L2_T0.88/best_checkpoint_50.24_T0.88.pth?download=true">model</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/ade20k/mask_transformer/L/g2tm_segm_L_L2_T0.88/variant.yml?download=true">config</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/ade20k/mask_transformer/L/g2tm_segm_L_L2_T0.88/log.txt?download=true">log</a></td>
    </tr>
</table>

## Cityscapes

We provide the evaluation results and the checkpoints of Segmenter models, that have been trained with G2TM applied at the 2nd layer (@2) with a varying threshold (curriculum) whose final value is 0.95.

### 768x768
<table>
    <tr>
        <th>Backbone</th>
        <th>Crop size</th>
        <th>mIoU</th>
        <th>Im/sec</th>
        <th>GFLOPs</th>
        <th colspan="3">Download</th>
    </tr>
    <tr>
        <td>ViT-T/16</td>
        <td>768x768</td>
        <td>73.5</td>
        <td>64.6</td>
        <td>43.5</td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes/mask_transformer/T/segm_T_CS/best_checkpoint_73.47.pth?download=true">model</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes/mask_transformer/T/segm_T_CS/variant.yml?download=true">config</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes/mask_transformer/T/segm_T_CS/log.txt?download=true">log</a></td>
    </tr>
    <tr>
        <td>ViT-T/16 + G2TM@2</td>
        <td>768x768</td>
        <td>72</td>
        <td>72.7</td>
        <td>28.9</td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes/mask_transformer/T/g2tm_segm_T_L2_T0.95_CS/best_checkpoint_71.98_T0.95.pth?download=true">model</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes/mask_transformer/T/g2tm_segm_T_L2_T0.95_CS/variant.yml?download=true">config</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes/mask_transformer/T/g2tm_segm_T_L2_T0.95_CS/log.txt?download=true">log</a></td>
    </tr>
    <tr>
        <td>ViT-S/16</td>
        <td>768x768</td>
        <td>76.6</td>
        <td>31.5</td>
        <td>116</td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes/mask_transformer/S/segm_S_CS/best_checkpoint_76.63.pth?download=true">model</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes/mask_transformer/S/segm_S_CS/variant.yml?download=true">config</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes/mask_transformer/S/segm_S_CS/log.txt?download=true">log</a></td>
    </tr>
    <tr>
        <td>ViT-S/16 + G2TM@2 </td>
        <td>768x768</td>
        <td>76.3</td>
        <td>46.2</td>
        <td>84</td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes/mask_transformer/S/g2tm_segm_S_L2_T0.95_CS/best_checkpoint_76.19.pth?download=true">model</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes/mask_transformer/S/g2tm_segm_S_L2_T0.95_CS/variant.yml?download=true">config</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes/mask_transformer/S/g2tm_segm_S_L2_T0.95_CS/log.txt?download=true">log</a></td>
    </tr>
    <tr>
        <td>ViT-B/16</td>
        <td>768x768</td>
        <td>77.6</td>
        <td>14.4</td>
        <td>348</td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes/mask_transformer/B/segm_B_CS/best_checkpoint_77.64.pth?download=true">model</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes/mask_transformer/B/segm_B_CS/variant.yml?download=true">config</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes/mask_transformer/B/segm_B_CS/log.txt?download=true">log</a></td>
    </tr>
    <tr>
        <td>ViT-B/16 + G2TM@2</td>
        <td>768x768</td>
        <td>76</td>
        <td>21.8</td>
        <td>230</td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes/mask_transformer/B/g2tm_segm_B_L2_T0.95_CS/best_checkpoint_75.99_T0.95.pth?download=true">model</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes/mask_transformer/B/g2tm_segm_B_L2_T0.95_CS/variant.yml?download=true">config</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes/mask_transformer/B/g2tm_segm_B_L2_T0.95_CS/log.txt?download=true">log</a></td>
    </tr>
    <tr>
        <td>ViT-L/16</td>
        <td>768x768</td>
        <td>79.1</td>
        <td>5.27</td>
        <td>1045</td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes/mask_transformer/L/segm_L_CS/best_checkpoint_79.06.pth?download=true">model</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes/mask_transformer/L/segm_L_CS/variant.yml?download=true">config</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes/mask_transformer/L/segm_L_CS/log.txt?download=true">log</a></td>
    </tr>
    <tr>
        <td>ViT-L/16 + G2TM@2</td>
        <td>768x768</td>
        <td>76.8</td>
        <td>9.76</td>
        <td>599</td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes/mask_transformer/L/g2tm_segm_L_L2_T0.95_CS/best_checkpoint_76.84.pth?download=true">model</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes/mask_transformer/L/g2tm_segm_L_L2_T0.95_CS/variant.yml?download=true">config</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes/mask_transformer/L/g2tm_segm_L_L2_T0.95_CS/log.txt?download=true">log</a></td>
    </tr>
</table>

### 1024x1024
<table>
    <tr>
        <th>Backbone</th>
        <th>Crop size</th>
        <th>mIoU</th>
        <th>Im/sec</th>
        <th>GFLOPs</th>
        <th colspan="3">Download</th>
    </tr>
    <tr>
        <td>ViT-T/16</td>
        <td>1024x1024</td>
        <td>73.1</td>
        <td>32.8</td>
        <td>117</td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes_large/mask_transformer/T/segm_T_CSL/best_checkpoint_73.14.pth?download=true">model</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes_large/mask_transformer/T/segm_T_CSL/variant.yml?download=true">config</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes_large/mask_transformer/T/segm_T_CSL/log.txt?download=true">log</a></td>
    </tr>
    <tr>
        <td>ViT-T/16 + G2TM@2</td>
        <td>1024x1024</td>
        <td>71.9</td>
        <td>38</td>
        <td>70.9</td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes_large/mask_transformer/T/g2tm_segm_T_L2_T0.95_CSL/best_checkpoint_71.92.pth?download=true">model</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes_large/mask_transformer/T/g2tm_segm_T_L2_T0.95_CSL/variant.yml?download=true">config</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes_large/mask_transformer/T/g2tm_segm_T_L2_T0.95_CSL/log.txt?download=true">log</a></td>
    </tr>
    <tr>
        <td>ViT-S/16</td>
        <td>1024x1024</td>
        <td>76.6</td>
        <td>15.7</td>
        <td>285</td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes_large/mask_transformer/S/segm_S_CSL/best_checkpoint_76.64.pth?download=true">model</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes_large/mask_transformer/S/segm_S_CSL/variant.yml?download=true">config</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes_large/mask_transformer/S/segm_S_CSL/log.txt?download=true">log</a></td>
    </tr>
    <tr>
        <td>ViT-S/16 + G2TM@2 </td>
        <td>1024x1024</td>
        <td>75.6</td>
        <td>20.9</td>
        <td>174</td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes_large/mask_transformer/S/g2tm_segm_S_L2_T0.95_CSL/best_checkpoint_75.41_T0.95.pth?download=true">model</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes_large/mask_transformer/S/g2tm_segm_S_L2_T0.95_CSL/variant.yml?download=true">config</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes_large/mask_transformer/S/g2tm_segm_S_L2_T0.95_CSL/log.txt?download=true">log</a></td>
    </tr>
    <tr>
        <td>ViT-B/16</td>
        <td>1024x1024</td>
        <td>77.1</td>
        <td>6.79</td>
        <td>776</td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes_large/mask_transformer/B/segm_B_CSL/best_checkpoint_77.11.pth?download=true">model</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes_large/mask_transformer/B/segm_B_CSL/variant.yml?download=true">config</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes_large/mask_transformer/B/segm_B_CSL/log.txt?download=true">log</a></td>
    </tr>
    <tr>
        <td>ViT-B/16 + G2TM@2</td>
        <td>1024x1024</td>
        <td>75.2</td>
        <td>11.2</td>
        <td>439</td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes_large/mask_transformer/B/g2tm_segm_B_L2_T0.95_CSL/best_checkpoint_75.15.pth?download=true">model</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes_large/mask_transformer/B/g2tm_segm_B_L2_T0.95_CSL/variant.yml?download=true">config</a></td>
        <td><a href="https://huggingface.co/v-bercy/g2tm/resolve/main/segm/cityscapes_large/mask_transformer/B/g2tm_segm_B_L2_T0.95_CSL/log.txt?download=true">log</a></td>
    </tr>
</table>

## Pascal Context
TBP
