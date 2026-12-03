# Yolov5 Nodes

Learning Loop Trainer and Detector Node for Yolov5 (object detection and classification of images). The DL part is based on https://github.com/ultralytics/yolov5
This repository is an implementation of Nodes that interact with the Zauberzeug Learning Loop using the [Zauberzeug Learning Loop Node Library](https://github.com/zauberzeug/learning_loop_node).

# Trainer Node

This node is used to train Yolov5 Models in the Learning Loop. It is based on [this image](https://docs.nvidia.com/deeplearning/frameworks/pytorch-release-notes/rel-25-01.html) running Python 3.12.
Trainer is tested with Nvidia Driver Version: 580.95.05 and CUDA Version: 13.0. Olders versions may not work.

## Hyperparameters

We support all native hyperparameters of YOLOv5. Their defaults are upstream's for the model variant: `hyp.scratch-low.yaml` for n and s, `hyp.scratch-med.yaml` for m and `hyp.scratch-high.yaml` for l and x, the P6 variants (`n6` … `x6`) included (cf. `trainer/app_code/yolov5/data/hyps/`). The flips `fliplr` and `flipud` stay off unless a training sets them (cf. `trainer/hyp_det.yaml`).
The trainer declares every hyperparameter it accepts in [`hyperparameters.py`](trainer/app_code/hyperparameters.py) — type, default, range and a short note — and reports that declaration to the Learning Loop; a hyperparameter the loop does not send takes its default. The six native ones whose upstream default differs between the sizes (`lrf`, `cls`, `obj`, `scale`, `mixup` and `copy_paste`) carry the defaults of the other variants in `default_by_variant`, so the loop shows the default of the variant a training uses.
Standard hyperparameters: `resolution`, `epochs`, `patience`, `max_batch_size`, `lr0`, `fliplr`, `flipud`, `flip_label_pairs` and `compute_validation_set`. All others, the native YOLOv5 ones included, are expert hyperparameters.
In addition, we support the following hyperparameters:

- `resolution`: The input size of the model, `832` by default. It must be a multiple of the model's largest stride (32, or 64 for the P6 `*6` variants) and at least twice that; otherwise the training fails before its first epoch.
- `epochs`: The number of epochs to train the model.
- `fliplr` and `flipud`: Flip half of the images horizontally or vertically. They are on or off rather than a probability.
- `patience`: The number of epochs without improvement after which the training stops early, `300` by default. `0` disables early stopping.
- `max_batch_size`: The largest batch size the training may use. It is measured rather than trusted: if it fits it is used as given, and if it does not, the largest size below it that does is used instead. `0` (the default) means 128. The training set bounds it as well: by an eighth of the training images, but never below 64. A training of fewer than 1 024 images therefore uses at most 64, and a `max_batch_size` above that bound is not tried as given. The training never uses fewer than 2 samples per batch, because validation halves the batch, so a `max_batch_size` of 1 is raised to 2. The value that was actually used is reported back as `batch_size` (see below).
- `detect_nms_conf_thres`: The confidence threshold for the NMS during validation. The confidence the model is published with, which the detectors and the trainer's own detections filter at, is picked at or above it.
- `detect_nms_iou_thres`: The IoU threshold for the NMS during inference and validation (not used for training).
- `compute_validation_set`: Whether to split a validation set off the train images to select models on (default `false`). The best model, the early stopping and the confidence threshold are chosen on the validation set, and the counts the Learning Loop shows are read on the test set at that confidence. By default both are the same images, which makes the reported scores optimistic. With `true`, about a tenth of the train images (chosen by image id, so the same images stay out when new ones arrive) becomes the validation set instead, and the test set is only ever reported on. A validation set sent by the Learning Loop is used whatever this parameter says. Must be `true` or `false` (`1`/`0` and `yes`/`no` work too); anything else stops the training. Needs at least two train images; with fewer the training stops. Detectors without their own `CONF_THRESHOLD` filter at the picked confidence.
- `upload_examples`, `upload_logs`: Also upload the example images or the training log with the [training results](#training-results) (default `false`).

Further, we support the following hyperparameters for point detection:

- `reset_points`: Whether to reset the size of the points after data augmentation.
- `point_sizes_by_id`: A dictionary that maps from point category uuids to the size of the points in the output (fractional size 0-1).
- `flip_label_pairs`: A list of pairs of point uuids that should be swapped when a horizontal flip is applied during data augmentation.

The trainer reports these hyperparameters back to the Learning Loop:

- `batch_size`: The batch size the training actually ran with, which is at most `max_batch_size` when that is set (but never below 2). Output only; never read as input, so a training resumed after a restart of the node measures again instead of taking its first run's result as its bound.
- `trainer_version`: The version of the trainer node, which the release build bakes into the docker image as `NODE_VERSION`. Locally built images report `unknown`. Output only; never read as input.

## Images

Trainer Docker-Images are published on https://hub.docker.com/r/zauberzeug/yolov5-trainer

Released images can be pulled with `docker pull zauberzeug/yolov5-trainer:A.B.C`, where `A.B.C` is the version of the release.
`zauberzeug/yolov5-trainer:latest` always points to the release marked as "Latest" on GitHub, also when a release is marked as latest only later (for example a promoted pre-release).

During development, i.e. when building the container from code it is recommended to use the script `docker.sh` in the folder `trainer` to build/start/interact with the image.
It is a thin wrapper: what differs about the sub-project is in `docker.conf` next to it, and the rest is `scripts/node-docker.sh`, a copy of which each node repository holds.
When using the script it is required to set up a .env file in the trainer folder that contains the loop-related configuration.
**Every variable in `.env` is passed into the container**, so a setting the node declares in `main.py` is set simply by naming it there. The following variables should be set (note that some are inherited from the [Zauberzeug Learning Loop Node Library](https://github.com/zauberzeug/learning_loop_node) ):

| Name                        | Purpose                                              | Value          | Default | Requi. only with ./docker.sh |
| --------------------------- | ---------------------------------------------------- | -------------- | ------- | ---------------------------- |
| CONTAINER_NAME              | Name of the docker container, not of the node in the loop | String    | yolov5_trainer | Yes                |
| HOST_PORT                   | Port on this machine mapped to the container         | Integer        | 7443    | Yes                          |
| LINKLL                      | Link the node library into the container?            | TRUE/FALSE     | FALSE   | Yes                          |
| TRAINING_SLOT_DIR           | Host directory the trainers on this machine share their GPU lock through; empty disables it | Path | /var/tmp/training_slot | Yes |
| UVICORN_RELOAD              | Enable hot-reload                                    | TRUE/FALSE/0/1 | FALSE   | No                           |
| RESTART_AFTER_TRAINING      | Auto-restart after training                          | TRUE/FALSE/0/1 | FALSE   | No                           |
| KEEP_OLD_TRAININGS          | Do not remove old trainings, when starting a new one | TRUE/FALSE/0/1 | FALSE   | No                           |
| DATALOADER_WORKERS          | Dataloader worker processes `train_det.py` uses, for training, validation and test alike. The node passes it as `--workers`, also when it resumes an interrupted training | Integer | available CPUs − 8, between 8 and 16; fewer than 10 CPUs: CPUs − 2 | No |
| IMAGE_CACHE                 | `ram` keeps the decoded images of a training in RAM, so each is decoded once instead of in every epoch. The caches of the training, validation and test images together take at most half of the memory available when the training starts, counting a container memory limit; a set that does not fit is loaded from disk as without the cache. `off` disables it | ram/off | ram | No |
| VRAM_LIMIT_GB               | Gigabytes of GPU memory a training may use. The batch size is probed against this limit instead of the whole card, and `train_det.py` and `pred_det.py` cap themselves to it, so a lower limit yields a smaller batch size rather than an out-of-memory error. Useful to share one GPU between processes. The limit is relative to the card's *total* memory, not to what is currently free | Number | 0 (no limit) | No |

## Interrupted Training

An incomplete training continues after a node restart when the saved job and training
folder remain available under the same node identity. The node resumes from
`result/weights/last.pt` with the saved batch size and options, without another batch-size
probe. Model weights, optimizer, EMA and its update count, learning-rate scheduler, AMP
scaler and early-stopping history are restored; an unfinished epoch is repeated, so results
are not bitwise identical to an uninterrupted run.

Every improving epoch saves only its EMA weights as `best.pt`, linked as the `epoch<n>.pt`
the node publishes to `published/latest.pt` once the Loop acknowledges it. The best
checkpoint is written before `last.pt`, and all checkpoints are replaced atomically; a best
checkpoint of an epoch whose `last.pt` was never written is discarded on resume. A completed
or early-stopped checkpoint goes straight to publication.

Training folders without `last.pt` fall back to `published/latest.pt`, which lacks the
scheduler, AMP-scaler and early-stopping records; the patience then starts at that epoch.

The checkpoint tests in `trainer/tests` run offline; `app_code/tests` needs a GPU and a
reachable Learning Loop.

## Several trainers on one GPU

Every trainer `docker.sh` starts on a machine mounts `/var/tmp/training_slot` — reachable for every user on the machine and kept across reboots — and takes the lock file in it (`TRAINING_SLOT_LOCK`, see the node library's README) for the duration of a training.
The other trainers on the machine — a second container of this image, or a trainer from another node repository that mounts the same directory — report `blocked` to the loop in the meantime instead of `idle`, so all of them can stay up without ever training at once.
The kernel drops the lock with the container, so a crash frees it by itself.
Set `TRAINING_SLOT_DIR` in `.env` to use another directory, or to the empty string for a trainer that has its GPU to itself.

## Training results

With each model, the trainer uploads the results of its training to the Learning Loop (see the node library's README): `results.csv`, `batch_size.json`, `opt.yaml`, `hyp.yaml`, `confusion_matrix_test.json` and `curves_test.json` from `result/`, and the training's `hyp.yaml` and `dataset.yaml`.
With `upload_examples: true` also `result/examples/`, with `upload_logs: true` also `last_training.log`.

# Detector Node

This node is used to run Yolov5 Models for object detection.
GPU Detector is tested with Nvidia Driver Version: 580.95.05 and CUDA Version: 13.0. Olders versions may not work.

## Images

Detector Images are published on https://hub.docker.com/r/zauberzeug/yolov5-detector.
There are two variants of the detector:

- to be deployed on a regular Linux computer, e.g. running Ubuntu (referred to as cloud-detectors)
- to be deployed on a Jetson Nano running Linux4Tegra (L4T)

Mandatory parameters are those described in [Zauberzeug Learning Loop Node Library](https://github.com/zauberzeug/learning_loop_node).
Besides, the following parameters may be set:

| Name                        | Purpose                                   | Value                     | Default | Required only with ./docker.sh |
| --------------------------- | ----------------------------------------- | ------------------------- | ------- | ------------------------------ |
| LINKLL                      | Link the node library into the container? | TRUE or FALSE             | FALSE   | Yes                            |
| CONTAINER_NAME              | Name of the docker container, not of the node in the loop | String     | yolov5_detector | Yes                  |
| HOST_PORT                   | Port on this machine mapped to the container | Integer               | 8004    | Yes                            |
| WEIGHT_TYPE                 | Data type to convert weights to           | String [FP32, FP16, INT8] | FP16    | No                             |
| IOU_THRESHOLD               | IoU threshold for NMS                     | Float                     | 0.45    | No                             |
| CONF_THRESHOLD              | Minimum confidence of a detection, overriding the one the model was trained with (0.2 for a model without one) | Float | unset | No |
| BUILDER_OPTIMIZATION_LEVEL  | TensorRT builder optimization level       | Integer [0-5]             | 3       | No                             |

Each of these is also a command line flag — `--weight-type`, `--iou-threshold`, `--conf-threshold`,
`--builder-optimization-level`; run the node with `--help` to see them. `NODE_HOST` and `NODE_PORT`
set the interface and port the node binds to inside the container.

Higher `BUILDER_OPTIMIZATION_LEVEL` values let the TensorRT builder benchmark more kernel tactics, which can yield faster inference at the cost of a longer engine build (the timing cache described below keeps later builds fast). The default of 3 is TensorRT's own: above it, the builder may pick tactics that compute wrong results without any error, depending on the GPU and the resolution. The level only applies while an engine is built, so changing it takes effect for the next model that has no engine yet — delete `model.engine` in the model folder to rebuild an existing one.

Local builds can be run with `./docker.sh run` (or `./docker.sh r`).

### Cloud-Detector (For Linux computers with Nvidia GPU)

Images can be pulled with `docker pull zauberzeug/yolov5-detector:A.B.C-cloud`, where `A.B.C` is the version of the release; `latest-cloud` points to the newest release.

### Cloud-CPU-Detector (For Linux computers without Nvidia GPU)

Images can be pulled with `docker pull zauberzeug/yolov5-detector:A.B.C-cloud-cpu`, where `A.B.C` is the version of the release; `latest-cloud-cpu` points to the newest release.

### L4T-Detector

Images can be pulled with `docker pull zauberzeug/yolov5-detector:A.B.C-jetson`, where `A.B.C` is the version of the release; `latest-jetson` points to the newest release.

## Get Detections

### Curl

```bash
curl --request POST -H 'mac: FF:FF:FF:FF:FF' -F 'file=@test.jpg' http://localhost:8004/detect
```

### Python

```python
headers = {'mac': '0:0:0:0', 'tags':  'some_tag'}
with open('test.jpg', 'rb') as f:
        data = [('file', f)]
        response = requests.post(
            'http://localhost:8004/detect', files=data, headers=headers)
```

# Formats

The trainer uses the `yolov5_pytorch` format identifier (`yolov5_cla_pytorch` for classification).
When it saves a model to the Learning Loop it saves the model as `yolov5_pytorch` and `yolov5_wts` (respectively `yolov5_cla_pytorch` and `yolov5_cla_wts` for classification).
The wts formats may be used by a detector running on a NVIDIA Jetson device to create an engine file as required by tensorrtx (see https://github.com/wang-xinyu/tensorrtx/tree/master/yolov5).

While building an engine the detector reads and updates a TensorRT timing cache at `trt_timing.cache` in the data folder, so later builds can reuse the kernel timings measured by earlier ones instead of benchmarking them again. The cache is safe to delete and is rebuilt automatically; TensorRT itself discards it when the GPU or the TensorRT version changed.

# License

This code is licensed under the [AGPL-3.0 License](https://opensource.org/license/agpl-v3/). The code in

- `trainer/app_code/yolov5`
- `trainer/app_code/train_cla.py`
- `trainer/app_code/train_det.py`
- `trainer/app_code/pred_cla.py`
- `trainer/app_code/pred_det.py`
- `detector_cla/app_code/yolov5`

is largely based on the repository https://github.com/ultralytics/yolov5 which is also published under the [AGPL-3.0 License] for non-commercial use.

### Original license disclaimer in https://github.com/ultralytics/yolov5:

Ultralytics offers two licensing options to accommodate diverse use cases:

- **AGPL-3.0 License**: This [OSI-approved](https://opensource.org/licenses/) open-source license is ideal for students and enthusiasts, promoting open collaboration and knowledge sharing. See the [LICENSE](https://github.com/ultralytics/yolov5/blob/master/LICENSE) file for more details.
- **Enterprise License**: Designed for commercial use, this license permits seamless integration of Ultralytics software and AI models into commercial goods and services, bypassing the open-source requirements of AGPL-3.0. If your scenario involves embedding our solutions into a commercial offering, reach out through [Ultralytics Licensing](https://ultralytics.com/license).
