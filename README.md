# Automatic Speech Recognition CTC-Conformer model with Pytorch

<p align="center">
  <a href="#about">About</a> •
  <a href="#installation">Installation</a> •
  <a href="#how-to-use">How To Use</a> •
  <a href="#hreport">Report</a> •
  <a href="#logs">Logs</a> •
  <a href="#license">License</a>
</p>

## About

This repository is my project from DLA course of HSE masters programm "AI". I've implemented a CTC-conformer ASR model based on [this](https://arxiv.org/abs/2005.08100) paper

See the task assignment [here](https://github.com/NickKar30/DLA-HSE-AI-masters-course/tree/main/hw/hw2).

## Installation

There are 2 ways, you can download and execute [demo notebook](https://github.com/nairary/myasr/blob/master/demo.ipynb) 

or clone repository manualy and execute [download_pretrained.py](https://github.com/nairary/myasr/blob/master/download_pretrained.py) script from its root with 
```bash
# installing dependencies
pip install -r requirements.txt

# dowloading model weights
python download_pretrained.py
```

## How to Use

To train models you need to execute train.py from root of the folder, this project supports hydra for configs
### Some examples
```bash
# You can specife all parameters you want via cli for train/inference like this
python train.py trainer.save_path="new/save/path" \
datasets="hew_dataset" \
+save_dir="there/were/no/parameter/like/this/but/you/added/it/with/+/symbol"

# Or use already existing config like this:
python train.py -cn example

# You can combine both ways:
python train.py -cn example \
trainer.save_path="new/save/path" \
datasets="hew_dataset" \
+save_dir="there/were/no/parameter/like/this/but/you/added/it/with/+/symbol"

#Take a look at configs, there are many parameters you may need to configure!
```
### Inference

I've made some configs for fast inference so you can use them!

```bash
# For librispeech-test-clean
python inference.py -cn librispeech_clean_inference

# For librispeech-test-other
python inference.py -cn librispeech_other_inference
```
There are more in demo [notebook](https://github.com/nairary/myasr/blob/master/demo.ipynb)!

## Report

I've made a [report](https://wandb.ai/aavalsamakin-hse-university/asr/reports/ASR-Report--VmlldzoxNTUwMDU0Mg?accessToken=yyp8q5ryly4k7bynwt0ll1z5rwilznu7mbryq2tik5k6exdmlf912j8b44ne3ch2) about procces of training this model, take a look!

## Logs

You may want to take a look on a [training logs](https://github.com/nairary/myasr/blob/master/final_train.log) of the final model 

## License

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](/LICENSE)
