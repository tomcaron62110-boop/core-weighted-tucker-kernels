# Public data sources and integrity hashes

Raw benchmark data are intentionally not redistributed in this repository.

## Digits

- scikit-learn `load_digits`
- Dataset provenance: UCI Optical Recognition of Handwritten Digits
- https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits
- DOI: https://doi.org/10.24432/C50P49

## LFW subset and stereo-motorcycle sample

Distributed with scikit-image.

- scikit-image project: https://scikit-image.org/
- paper DOI: https://doi.org/10.7717/peerj.453

## Indian Pines and Pavia University

Official public scene page:

- https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes

Expected formal-input hashes:

```text
Indian_pines_corrected.mat
  SHA256 ec2f8808710919d566f70f0d4aa885aae1ddfd42b734aba71c5e12ca65450939
Indian_pines_gt.mat
  SHA256 65c4687a8ab04f6da4789799bc3bc4f6e88bccac3ed6a2e6ae367e5e6b9e429c
PaviaU.mat
  SHA256 28447fa87f7a5797845e9a189c0da85e23b1d06a4ba7361e5ff44efbf834d2fb
PaviaU_gt.mat
  SHA256 23f6a426928f9b32984adffe659e29f554f9fb6c93b5a107528d308d5087a829
```

The experiment scripts reject mismatched formal HSI inputs.
