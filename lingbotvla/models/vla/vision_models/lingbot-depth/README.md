# LingBot-Depth: Masked Depth Modeling for Spatial Perception

This directory contains a trimmed copy of [LingBot-Depth](https://github.com/robbyant/lingbot-depth).
QSafe loads `mdm.model.v2.MDMModel` as a depth teacher. For standalone examples and the
[technical report](https://arxiv.org/abs/2601.17895), see the upstream project.
The original [legal disclaimer](LEGAL.md) applies.

## Citation

If you find this work useful for your research, please cite:

```bibtex
@article{lingbot-depth2026,
  title={Masked Depth Modeling for Spatial Perception},
  author={Tan, Bin and Sun, Changjiang and Qin, Xiage and Adai, Hanat and Fu, Zelin and Zhou, Tianxiang and Zhang, Han and Xu, Yinghao and Zhu, Xing and Shen, Yujun and Xue, Nan},
  journal={arXiv preprint arXiv:[2601.17895]},
  year={2026}
}
```

Please also consider citing DINOv2, which serves as our backbone:

```bibtex
@article{oquab2023dinov2,
  title={DINOv2: Learning Robust Visual Features without Supervision},
  author={Oquab, Maxime and Darcet, Timothée and Moutakanni, Theo and Vo, Huy and Szafraniec, Marc and Khalidov, Vasil and Fernandez, Pierre and Haziza, Daniel and Massa, Francisco and El-Nouby, Alaaeldin and others},
  journal={Transactions on Machine Learning Research},
  year={2024}
}
```

## License

This project is released under the Apache License 2.0. See [LICENSE](LICENSE) file for details.

## Acknowledgments

This work builds upon several excellent open-source projects:

- [DINOv2](https://github.com/facebookresearch/dinov2) - Self-supervised vision transformer backbone
- [Masked Autoencoders](https://github.com/facebookresearch/mae) - Self-supervised learning framework
- The broader open-source computer vision and robotics communities
