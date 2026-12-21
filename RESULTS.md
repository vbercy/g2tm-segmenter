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
        <td><a href="https://drive.google.com/file/d/1ekOPyr0ydbv1rYqAOolSxj3nxFJWGP94/view?usp=sharing">model</a></td>
        <td><a href="https://drive.google.com/file/d/1vVvX0-KwnsAd5xbsqbUq2MYxNJGQI7UT/view?usp=sharing">config</a></td>
        <td><a href="https://drive.google.com/file/d/1q5xgTdZbGhLFGo10LZSqGuS7HjuIk0yw/view?usp=sharing">log</a></td>
    </tr>
    <tr>
        <td>ViT-Ti/16 + G2TM@2 </td>
        <td>512x512</td>
        <td>39.9</td>
        <td>136.5</td>
        <td>7.8</td>
        <td><a href="https://drive.google.com/file/d/1sFaxHZue_Gv01HC7wMCB4DGtoeHUgqvx/view?usp=sharing">model</a></td>
        <td><a href="https://drive.google.com/file/d/11fCMIdQtKZC2oLrOIPegTe7JZh5hT_c2/view?usp=sharing">config</a></td>
        <td><a href="https://drive.google.com/file/d/1l6PLDpXYyFm7467SAYjAPg-27PuM_Tvz/view?usp=sharing">log</a></td>
    </tr>
    <tr>
        <td>ViT-S/16</td>
        <td>512x512</td>
        <td>46.5</td>
        <td>94.9</td>
        <td>38.6</td>
        <td><a href="https://drive.google.com/file/d/1aozHS8jO2dZ2HCQ9eN6K_x9bwrk5OCFq/view?usp=sharing">model</a></td>
        <td><a href="https://drive.google.com/file/d/1tTjEYuSjo2xmfKbspV4Z8E2LHN4xKWzY/view?usp=sharing">config</a></td>
        <td><a href="https://drive.google.com/file/d/13Ey-ODqUPVGzOtEElOs8drptNtTIaY3q/view?usp=sharing">log</a></td>
    </tr>
    <tr>
        <td>ViT-S/16 + G2TM@2</td>
        <td>512x512</td>
        <td>46.6</td>
        <td>105.5</td>
        <td>26.1</td>
        <td><a href="https://drive.google.com/file/d/1CRgccKfekyEUPX2r_2hSCFK-w52JdZZU/view?usp=sharing">model</a></td>
        <td><a href="https://drive.google.com/file/d/1doXRKPCJflYOdbKQBf9boJAyxyep93Np/view?usp=sharing">config</a></td>
        <td><a href="https://drive.google.com/file/d/16F7PhFwZMciCp7TTYveec2EMCnDvaajN/view?usp=sharing">log</a></td>
    </tr>
    <tr>
        <td>ViT-B/16</td>
        <td>512x512</td>
        <td>49.6</td>
        <td>43.2</td>
        <td>129.6</td>
        <td><a href="https://drive.google.com/file/d/1nJRKYwUA4MR8iGsK0mY6-Y-extp5SZqO/view?usp=sharing">model</a></td>
        <td><a href="https://drive.google.com/file/d/14wN98EyZpr6zziS0PcQGc911TMIz6foM/view?usp=sharing">config</a></td>
        <td><a href="https://drive.google.com/file/d/13qryg_nFj07kGHwt8prtE7QZKw5q1_mo/view?usp=sharing">log</a></td>
    </tr>
    <tr>
        <td>ViT-B/16 + G2TM@2 </td>
        <td>512x512</td>
        <td>48.1</td>
        <td>57.9</td>
        <td>82.5</td>
        <td><a href="https://drive.google.com/file/d/1bvVFPjzt17Xru1viDtcrK8s7KAGAxpFo/view?usp=sharing">model</a></td>
        <td><a href="https://drive.google.com/file/d/1HuZanvY7vGSpfDZBh5pmpn7hChl0TX6o/view?usp=sharing">config</a></td>
        <td><a href="https://drive.google.com/file/d/13qryg_nFj07kGHwt8prtE7QZKw5q1_mo/view?usp=sharing">log</a></td>
    </tr>
    <tr>
        <td>ViT-L/16</td>
        <td>512x512</td>
        <td>52.3</td>
        <td>15</td>
        <td>400.1</td>
        <td><a href="https://drive.google.com/file/d/1kli4aMw8PwSydhYYbPmqKqRbviOmDIFK/view?usp=sharing">model</a></td>
        <td><a href="https://drive.google.com/file/d/164U7m_9rztMcrxz4tZE36rsvOaJ_wef3/view?usp=sharing">config</a></td>
        <td><a href="https://drive.google.com/file/d/1NFGeOjboyPPFC2GAfDoMCbiApwb4qbv_/view?usp=sharing">log</a></td>
    </tr>
    <tr>
        <td>ViT-L/16 + G2TM@2 </td>
        <td>512x512</td>
        <td>50</td>
        <td>26</td>
        <td>211</td>
        <td><a href="https://drive.google.com/file/d/12l5Jb9ZJRpCjGB1ZTEo0ui7E32Ch-ajj/view?usp=sharing">model</a></td>
        <td><a href="https://drive.google.com/file/d/1lDL_y31l0I5tWnc1nHOB2Mmzo4Q-gV0u/view?usp=sharing">config</a></td>
        <td><a href="https://drive.google.com/file/d/1OH-qrpVQDyYH0Lg3bwSHSidw0GzYOnsk/view?usp=sharing">log</a></td>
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
        <td><a href="https://drive.google.com/file/d/1QGWz5k6RevMb2lhS82wh6rYO7Kk0w0kG/view?usp=sharing">model</a></td>
        <td><a href="https://drive.google.com/file/d/1dTteEBXYSEAYL4BL-8Vyr6SWZ4rzwdGd/view?usp=sharing">config</a></td>
        <td><a href="https://drive.google.com/file/d/1FMaaatwUBMir1sOn3-Gd2BZTtBk83ZgS/view?usp=sharing">log</a></td>
    </tr>
    <tr>
        <td>ViT-T/16 + G2TM@2</td>
        <td>768x768</td>
        <td>72</td>
        <td>72.7</td>
        <td>28.9</td>
        <td><a href="https://drive.google.com/file/d/1G8IUwvz87YT8UokEUJTV1_xkH8GI7-M_/view?usp=sharing">model</a></td>
        <td><a href="https://drive.google.com/file/d/1zkh6uEXGpjOV5tISHwDYBwUM6CSxqyxH/view?usp=sharing">config</a></td>
        <td><a href="https://drive.google.com/file/d/1GqUfjC5_DK1B7Cn68_WSFEEjwpadOK6-/view?usp=sharing">log</a></td>
    </tr>
    <tr>
        <td>ViT-S/16</td>
        <td>768x768</td>
        <td>76.6</td>
        <td>31.5</td>
        <td>116</td>
        <td><a href="https://drive.google.com/file/d/1GHDcyZsW-Pdvzh9bwwUao2PCK4TYFsmB/view?usp=sharing">model</a></td>
        <td><a href="https://drive.google.com/file/d/1nzvLKec2skrSG9mUIjXjGHHXvPWmUwDv/view?usp=sharing">config</a></td>
        <td><a href="https://drive.google.com/file/d/14xVIgNOrMLqMaqZKudPrd-RjWU-5bFBp/view?usp=sharing">log</a></td>
    </tr>
    <tr>
        <td>ViT-S/16 + G2TM@2 </td>
        <td>768x768</td>
        <td>76.3</td>
        <td>46.2</td>
        <td>84</td>
        <td><a href="https://drive.google.com/file/d/1VV9rV2Xct3jfW3rN_324nDUJ5vD_QaEO/view?usp=sharing">model</a></td>
        <td><a href="https://drive.google.com/file/d/1_kifTW7UuyJtmASwz6uGbZ688GHD_-cx/view?usp=sharing">config</a></td>
        <td><a href="https://drive.google.com/file/d/1kI62uj9KIRefiaFcmBNK4-HOAyOE308C/view?usp=sharing">log</a></td>
    </tr>
    <tr>
        <td>ViT-B/16</td>
        <td>768x768</td>
        <td>77.6</td>
        <td>14.4</td>
        <td>348</td>
        <td><a href="https://drive.google.com/file/d/1G813mt1zZRv59uBUZ5umVXKLRuqqAEk8/view?usp=sharing">model</a></td>
        <td><a href="https://drive.google.com/file/d/1lFPu75TrR3g78NxKe3sj-nUPJIrP7295/view?usp=sharing">config</a></td>
        <td><a href="https://drive.google.com/file/d/1WDroDpp5OSgjHLDe_InMnDZ9vHIgQELw/view?usp=sharing">log</a></td>
    </tr>
    <tr>
        <td>ViT-B/16 + G2TM@2</td>
        <td>768x768</td>
        <td>76</td>
        <td>21.8</td>
        <td>230</td>
        <td><a href="https://drive.google.com/file/d/1YLr6d80ZqJoAizIKVuFr06pMXEC2Zv58/view?usp=sharing">model</a></td>
        <td><a href="https://drive.google.com/file/d/13vIk0GaR1AuTjHz7q4sAIcHHerKSe2i-/view?usp=sharing">config</a></td>
        <td><a href="https://drive.google.com/file/d/1pPQmT483v4qKd3TfIEwvhT8dIhmL75qF/view?usp=sharing">log</a></td>
    </tr>
    <tr>
        <td>ViT-L/16</td>
        <td>768x768</td>
        <td>79.1</td>
        <td>5.27</td>
        <td>1045</td>
        <td><a href="https://drive.google.com/file/d/1Uxnatc4YNoO4YMTxp1OozfGqt9tnVUuX/view?usp=sharing">model</a></td>
        <td><a href="https://drive.google.com/file/d/104jJsVKN76QHC1Cf_qjwooFE9hMBUNFQ/view?usp=sharing">config</a></td>
        <td><a href="https://drive.google.com/file/d/1YlIPltnD1WP6GbUWm9W709eS7lX2d1p3/view?usp=sharing">log</a></td>
    </tr>
    <tr>
        <td>ViT-L/16 + G2TM@2</td>
        <td>768x768</td>
        <td>76.8</td>
        <td>9.76</td>
        <td>599</td>
        <td><a href="https://drive.google.com/file/d/1oGAg8cjaXMGZK-1N9SSIGjy7Ol7qkzt4/view?usp=sharing">model</a></td>
        <td><a href="https://drive.google.com/file/d/13KTOBE10c0Sq6nyxvr_BdBf6pPPMWosd/view?usp=sharing">config</a></td>
        <td><a href="https://drive.google.com/file/d/1E2cj-FdITAMQRYC-wPBY6eQsSx-feLJF/view?usp=sharing">log</a></td>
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
        <td><a href="https://drive.google.com/file/d/1FCpylzyZb4e5OgMsrkL5E9M4SoiLEQ89/view?usp=sharing">model</a></td>
        <td><a href="https://drive.google.com/file/d/1vzGpW1BXnyP1VfKMPQOUvYLKbt_X7dwo/view?usp=sharing">config</a></td>
        <td><a href="https://drive.google.com/file/d/18TqDi4xDVZYVztshw9mTW2bE0Zb_vDNg/view?usp=sharing">log</a></td>
    </tr>
    <tr>
        <td>ViT-T/16 + G2TM@2</td>
        <td>1024x1024</td>
        <td>71.9</td>
        <td>38</td>
        <td>70.9</td>
        <td><a href="https://drive.google.com/file/d/1oyzGKhCpRCiojuRGrhjainS0DVp-FAHP/view?usp=sharing">model</a></td>
        <td><a href="https://drive.google.com/file/d/1JwDiWd9EKHSNpLuGIollUbZ8_Zxw6lr0/view?usp=sharing">config</a></td>
        <td><a href="https://drive.google.com/file/d/1H5I8tTm953cPEP0MoXWPOu-8Aq3ijFyp/view?usp=sharing">log</a></td>
    </tr>
    <tr>
        <td>ViT-S/16</td>
        <td>1024x1024</td>
        <td>76.6</td>
        <td>15.7</td>
        <td>285</td>
        <td><a href="https://drive.google.com/file/d/1CDamhdcOWSAe2-zcEFdtcCuq-sa-W379/view?usp=sharing">model</a></td>
        <td><a href="https://drive.google.com/file/d/1D_w6OHaay0lKAiC5cEe3Ayp0kkjJkd31/view?usp=sharing">config</a></td>
        <td><a href="https://drive.google.com/file/d/1TT1qlF5dBl3M-hAtYWV9qH4QU0bReYcn/view?usp=sharing">log</a></td>
    </tr>
    <tr>
        <td>ViT-S/16 + G2TM@2 </td>
        <td>1024x1024</td>
        <td>75.6</td>
        <td>20.9</td>
        <td>174</td>
        <td><a href="https://drive.google.com/file/d/1YpTZHWpCV2IxeH9THIIA-Ish6ssB8rRa/view?usp=sharing">model</a></td>
        <td><a href="https://drive.google.com/file/d/1XJklS1bamJAP0DELnRsVjSAwL-LoLUn0/view?usp=sharing">config</a></td>
        <td><a href="https://drive.google.com/file/d/1DR25DE4ch0wMHhI65GQq60y671QKy1du/view?usp=sharing">log</a></td>
    </tr>
    <tr>
        <td>ViT-B/16</td>
        <td>1024x1024</td>
        <td>77.1</td>
        <td>6.79</td>
        <td>776</td>
        <td><a href="https://drive.google.com/file/d/1vtOiqsOk2a7YN3iscDZ8E9zLhuVpE6Tm/view?usp=sharing">model</a></td>
        <td><a href="https://drive.google.com/file/d/1WZl3vf3csUo_ohIk9M6JBU8ETV7MOgIX/view?usp=sharing">config</a></td>
        <td><a href="https://drive.google.com/file/d/1EGdlN5Ny0An3CWBzSn4pdxz5MsdS0cQF/view?usp=sharing">log</a></td>
    </tr>
    <tr>
        <td>ViT-B/16 + G2TM@2</td>
        <td>1024x1024</td>
        <td>75.2</td>
        <td>11.2</td>
        <td>439</td>
        <td><a href="https://drive.google.com/file/d/1EIhiCwyb-Hz5s3Fi5BR86bTpyE-kRd2r/view?usp=sharing">model</a></td>
        <td><a href="https://drive.google.com/file/d/1Tn1DkHgdW5PpNA4XnkKeSVIfZarhdU0F/view?usp=sharing">config</a></td>
        <td><a href="https://drive.google.com/file/d/1rOveqv3O8suruKWUgBWr6GhviMDmYB8d/view?usp=sharing">log</a></td>
    </tr>
</table>

## Pascal Context
TBP
